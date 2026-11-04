"""Metrics, threshold selection, per-category analysis, bootstrap CIs,
publication plots/tables and the evaluation CLI.

All figures/tables consumed by the report are produced here from real
experiment outputs (no hand-written numbers). The training pipeline and the
stand-alone CLI (`python -m src.models.evaluate`) share the same code path, so
a saved model can be re-evaluated without retraining.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import matplotlib

# Scripts/CLIs must never open a GUI window: Tk's teardown crashes the
# interpreter on exit (Tcl_AsyncDelete). Notebooks keep the backend IPython
# already selected (ipykernel is importable there).
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg", force=False)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import repo_root as _repo_root

PARTIAL_AUC_MAX_FPR = 0.05
BOOTSTRAP_CI_METRICS = ("precision", "recall", "f1", "fpr")


def setup_style() -> None:
    """Apply the shared publication style (call once per session/notebook)."""
    sns.set_theme(style="whitegrid", context="talk")
    matplotlib.rcParams["figure.dpi"] = 110


setup_style()


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def compute_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_score: Sequence[float] | None = None,
    partial_auc_max_fpr: float | None = PARTIAL_AUC_MAX_FPR,
) -> dict[str, Any]:
    """Threshold metrics plus (when scores are given) ROC-AUC, AP and partial AUC.

    ``partial_auc_max_fpr`` is the standardised partial ROC-AUC below that FPR —
    the quantity the model is tuned and deployed for.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel())
    out: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "fnr": float(fn / (fn + tp)) if (fn + tp) else 0.0,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "support": int(len(y_true)),
    }
    if y_score is not None and len(np.unique(y_true)) > 1:
        y_score = np.asarray(y_score, dtype=float)
        out["roc_auc"] = float(roc_auc_score(y_true, y_score))
        out["avg_precision"] = float(average_precision_score(y_true, y_score))
        if partial_auc_max_fpr is not None:
            out["partial_auc"] = float(
                roc_auc_score(y_true, y_score, max_fpr=partial_auc_max_fpr)
            )
        else:
            out["partial_auc"] = None
    else:
        out["roc_auc"] = None
        out["avg_precision"] = None
        out["partial_auc"] = None
    return out


def predict_at_threshold(y_score: Sequence[float], threshold: float) -> np.ndarray:
    return (np.asarray(y_score, dtype=float) >= threshold).astype(int)


def best_threshold_by_f1(
    y_true: Sequence[int], y_score: Sequence[float]
) -> tuple[float, dict[str, Any]]:
    """Sweep candidate thresholds on validation scores; maximise F1."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    if y_score.size == 0:
        raise RuntimeError("No candidate thresholds: score array is empty")
    candidates = np.unique(np.quantile(y_score, np.linspace(0.01, 0.99, 99)))
    best_t, best_m, best_f1 = 0.5, None, -1.0
    for t in candidates:
        m = compute_metrics(y_true, predict_at_threshold(y_score, t))
        if m["f1"] > best_f1:
            best_t, best_m, best_f1 = float(t), m, m["f1"]
    if best_m is None:
        raise RuntimeError("Threshold sweep produced no result")
    return best_t, best_m


def best_threshold_by_fpr_cap(
    y_true: Sequence[int], y_score: Sequence[float], max_fpr: float
) -> tuple[float, dict[str, Any]]:
    """Maximise recall subject to FPR <= max_fpr (safe operating point).

    Ties (equal recall) are broken by the lower FPR, i.e. the more conservative
    threshold. A threshold of 1.0 always satisfies the constraint (no positives).
    """
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    candidates = np.unique(
        np.concatenate([np.quantile(y_score, np.linspace(0.0, 1.0, 201)), [1.0]])
    )
    best_t, best_key = 1.0, None
    for t in candidates:
        m = compute_metrics(y_true, predict_at_threshold(y_score, t))
        if m["fpr"] > max_fpr:
            continue
        key = (m["recall"], -m["fpr"])
        if best_key is None or key > best_key:
            best_t, best_key = float(t), key
    metrics = compute_metrics(y_true, predict_at_threshold(y_score, best_t), y_score)
    return best_t, metrics


def bootstrap_metric_cis(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    *,
    metrics: Sequence[str] = BOOTSTRAP_CI_METRICS,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Percentile-bootstrap 95% CIs for thresholded metrics (resampled rows)."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if len(y_true) == 0:
        return {m: {"point": float("nan"), "ci_low": float("nan"),
                    "ci_high": float("nan")} for m in metrics}
    point = compute_metrics(y_true, y_pred, partial_auc_max_fpr=None)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    samples: dict[str, list[float]] = {m: [] for m in metrics}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        m = compute_metrics(y_true[idx], y_pred[idx], partial_auc_max_fpr=None)
        for key in metrics:
            samples[key].append(m[key])
    out: dict[str, dict[str, float]] = {}
    for key in metrics:
        arr = np.asarray(samples[key], dtype=float)
        lo, hi = np.percentile(arr, [2.5, 97.5])
        out[key] = {
            "point": float(point[key]),
            "ci_low": float(lo),
            "ci_high": float(hi),
            "n_boot": int(n_boot),
        }
    return out


def per_category_recall(
    df: pd.DataFrame, y_pred: Sequence[int], category_col: str = "attack_cat"
) -> pd.DataFrame:
    """Recall per attack category plus normal-traffic specificity (test split)."""
    y_true = df["label"].astype(int).to_numpy()
    y_pred = np.asarray(y_pred, dtype=int)
    rows = []
    for cat in sorted(df[category_col].unique()):
        mask = (df[category_col] == cat).to_numpy()
        y_c, p_c = y_true[mask], y_pred[mask]
        support = int(mask.sum())
        if cat.strip().lower() == "normal":
            detected = int((p_c == 0).sum())          # correctly kept normal flows
            recall = detected / support if support else 0.0
            rows.append({
                "category": "Normal", "support": support, "correctly_handled": detected,
                "recall": recall, "metric": "specificity (normal kept)",
            })
        else:
            detected = int((p_c == 1).sum())          # attacks caught
            recall = detected / support if support else 0.0
            rows.append({
                "category": cat, "support": support, "correctly_handled": detected,
                "recall": recall, "metric": "attack recall",
            })
    table = pd.DataFrame(rows).sort_values("support", ascending=False).reset_index(drop=True)
    return table


# --------------------------------------------------------------------------- #
# Inference timing (the controller's hot path)
# --------------------------------------------------------------------------- #
def measure_inference(
    model: Any, X_test: pd.DataFrame, n_single: int = 300, seed: int = 42
) -> dict[str, Any]:
    """Latency of the exact production code paths.

    Mirrors ``ModelBundle``: single-row scoring runs with ``n_jobs=1`` (parallel
    dispatch dominates tiny calls), batch scoring runs with ``n_jobs=-1``
    (the controller's micro-batch path). ``n_jobs`` is restored afterwards.
    """
    previous_jobs = getattr(model, "n_jobs", None)
    rows = [X_test.iloc[i].tolist() for i in range(len(X_test))]

    if previous_jobs is not None:
        model.n_jobs = -1
    model.predict_proba([rows[0]])  # warm-up (incl. worker pool)
    t0 = time.perf_counter()
    model.predict_proba(rows)
    batch_us = (time.perf_counter() - t0) / len(rows) * 1e6

    if previous_jobs is not None:
        model.n_jobs = 1
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(rows), size=min(n_single, len(rows)), replace=False)
    lat = []
    for i in idx:
        t = time.perf_counter()
        model.predict_proba([rows[i]])
        lat.append((time.perf_counter() - t) * 1000.0)

    if previous_jobs is not None:
        model.n_jobs = previous_jobs
    return {
        "single_flow_ms": {
            "mean": float(np.mean(lat)),
            "median": float(np.median(lat)),
            "p95": float(np.percentile(lat, 95)),
            "samples": int(len(lat)),
            "n_jobs": 1,
        },
        "batch_us_per_flow": float(batch_us),
        "batch_size": int(len(rows)),
        "batch_n_jobs": -1,
    }


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def _savefig(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_confusion_matrix(
    y_true: Sequence[int], y_pred: Sequence[int], path: Path, title: str = "Test set"
) -> Path:
    cm = confusion_matrix(np.asarray(y_true, int), np.asarray(y_pred, int), labels=[0, 1])
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, data, fmt, lbl in (
        (axes[0], cm, "d", "counts"),
        (axes[1], cm_norm, ".2%", "row-normalised"),
    ):
        sns.heatmap(
            data, annot=True, fmt=fmt, cmap="Blues", cbar=False, ax=ax,
            xticklabels=["normal (0)", "attack (1)"],
            yticklabels=["normal (0)", "attack (1)"],
            annot_kws={"size": 14},
        )
        ax.set_xlabel("predicted")
        ax.set_ylabel("actual")
        ax.set_title(f"{title} — {lbl}")
    fig.tight_layout()
    return _savefig(fig, path)


def plot_roc_pr(y_true: Sequence[int], y_score: Sequence[float], path: Path) -> Path:
    y_true = np.asarray(y_true, int)
    y_score = np.asarray(y_score, float)
    fpr, tpr, _ = roc_curve(y_true, y_score)
    prec, rec, _ = precision_recall_curve(y_true, y_score)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(fpr, tpr, lw=2, label=f"RF (AUC={roc_auc_score(y_true, y_score):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="chance")
    axes[0].set(xlabel="false positive rate", ylabel="true positive rate", title="ROC")
    axes[1].plot(rec, prec, lw=2, label=f"RF (AP={average_precision_score(y_true, y_score):.3f})")
    axes[1].axhline(y_true.mean(), color="k", ls="--", lw=1, label="prevalence")
    axes[1].set(xlabel="recall", ylabel="precision", title="Precision–Recall")
    for ax in axes:
        ax.legend(loc="lower right", fontsize=10)
    fig.tight_layout()
    return _savefig(fig, path)


def plot_threshold_selection(
    y_true: Sequence[int],
    y_score: Sequence[float],
    threshold: float,
    max_fpr: float,
    path: Path,
) -> Path:
    """Validation recall/FPR across candidate thresholds with the chosen point."""
    y_true = np.asarray(y_true, int)
    y_score = np.asarray(y_score, float)
    candidates = np.unique(np.quantile(y_score, np.linspace(0.0, 1.0, 201)))
    recalls, fprs = [], []
    for t in candidates:
        m = compute_metrics(y_true, predict_at_threshold(y_score, t),
                            partial_auc_max_fpr=None)
        recalls.append(m["recall"])
        fprs.append(m["fpr"])
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(candidates, recalls, lw=2, label="recall", color="#c05621")
    ax.plot(candidates, fprs, lw=2, label="FPR", color="#2b6cb0")
    ax.axhline(max_fpr, ls=":", color="grey", lw=1.5, label=f"FPR cap = {max_fpr:.2f}")
    ax.axvline(threshold, ls="--", color="k", lw=1.5, label=f"chosen t = {threshold:.3f}")
    chosen = compute_metrics(y_true, predict_at_threshold(y_score, threshold),
                             partial_auc_max_fpr=None)
    ax.annotate(
        f"recall {chosen['recall']:.3f} @ FPR {chosen['fpr']:.3f}",
        xy=(threshold, chosen["recall"]), xytext=(12, -22),
        textcoords="offset points", fontsize=10,
        arrowprops=dict(arrowstyle="->", lw=1),
    )
    ax.set(xlabel="decision threshold", ylabel="rate", title="Operating point selection (validation)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=10, loc="center right")
    fig.tight_layout()
    return _savefig(fig, path)


def plot_feature_importance(
    importances: Sequence[float], feature_order: Sequence[str], path: Path
) -> Path:
    imp = pd.Series(np.asarray(importances, float), index=list(feature_order)).sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    imp.plot.barh(ax=ax, color="#2b6cb0")
    ax.set_xlabel("mean impurity decrease (Gini importance)")
    ax.set_title("Random Forest — feature importance")
    for i, (name, val) in enumerate(imp.items()):
        ax.text(val + imp.max() * 0.01, i, f"{val:.3f}", va="center", fontsize=9)
    fig.tight_layout()
    return _savefig(fig, path)


def plot_per_category_recall(table: pd.DataFrame, path: Path) -> Path:
    plot_df = table.copy().sort_values("recall")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = ["#c05621" if m.startswith("attack") else "#2f855a" for m in plot_df["metric"]]
    ax.barh(plot_df["category"], plot_df["recall"], color=colors)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("recall")
    ax.set_title("Detection rate per attack category (held-out test split)")
    for i, v in enumerate(plot_df["recall"]):
        ax.text(min(v + 0.01, 1.01), i, f"{v:.2f}", va="center", fontsize=9)
    fig.tight_layout()
    return _savefig(fig, path)


def plot_split_distribution(splits: dict[str, dict], path: Path) -> Path:
    rows = []
    for name, info in splits.items():
        for label, count in info["label_counts"].items():
            rows.append({"split": name, "label": "normal" if str(label) == "0" else "attack",
                         "rows": count})
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=df, x="split", y="rows", hue="label", ax=ax,
                hue_order=["normal", "attack"], palette=["#2b6cb0", "#c05621"])
    ax.set_title("Rows per split after cleaning and leakage control")
    ax.set_xlabel("")
    fig.tight_layout()
    return _savefig(fig, path)


def plot_score_distribution(
    y_true: Sequence[int], y_score: Sequence[float], threshold: float, path: Path
) -> Path:
    y_true = np.asarray(y_true, int)
    y_score = np.asarray(y_score, float)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.linspace(0, 1, 41)
    ax.hist(y_score[y_true == 0], bins=bins, alpha=0.65, label="normal", color="#2b6cb0")
    ax.hist(y_score[y_true == 1], bins=bins, alpha=0.65, label="attack", color="#c05621")
    ax.axvline(threshold, color="k", ls="--", label=f"threshold={threshold:.3f}")
    ax.set(xlabel="decision score P̂(attack)", ylabel="flows",
           title="Decision scores on the test split")
    ax.legend(fontsize=10)
    fig.tight_layout()
    return _savefig(fig, path)


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def metrics_markdown(metrics: dict[str, Any], title: str) -> str:
    lines = [f"### {title}", "", "| metric | value |", "|---|---|"]
    for key in ["accuracy", "precision", "recall", "f1", "fpr", "fnr",
                "roc_auc", "avg_precision", "partial_auc", "tn", "fp", "fn", "tp"]:
        v = metrics.get(key)
        if v is None:
            continue
        lines.append(f"| {key} | {v:.4f} |" if isinstance(v, float) else f"| {key} | {v} |")
    lines.append("")
    return "\n".join(lines)


def save_table(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


# --------------------------------------------------------------------------- #
# Full evaluation export (shared by training and the CLI)
# --------------------------------------------------------------------------- #
def _split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    from src.features import build_feature_frame

    X = build_feature_frame(df)
    y = df["label"].astype(int).to_numpy()
    return X, y


def evaluate_model(
    *,
    model: Any,
    splits: dict[str, pd.DataFrame],
    threshold: float,
    threshold_payload: dict[str, Any],
    baseline: Any,
    baseline_calibration: dict[str, Any] | None,
    prep_report: dict[str, Any],
    figures_dir: Path,
    tables_dir: Path,
    evaluation_path: Path,
    seed: int = 42,
    max_fpr: float = PARTIAL_AUC_MAX_FPR,
    bootstrap_iterations: int = 1000,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    """Score val/test, write figures + tables + evaluation.json, return the dict.

    Shared verbatim by ``run_training`` and ``python -m src.models.evaluate`` so
    re-evaluating a saved model cannot drift from the reported numbers.
    """
    from src.features import FEATURE_ORDER

    X_val, y_val = _split_xy(splits["val"])
    X_test, y_test = _split_xy(splits["test"])

    # The forest is fitted on plain arrays (controller hot path); score arrays
    # too so sklearn never warns about feature names.
    val_proba = model.predict_proba(X_val.to_numpy())[:, 1]
    val_labels = predict_at_threshold(val_proba, threshold)
    val_metrics = compute_metrics(y_val, val_labels, val_proba)
    baseline_val = compute_metrics(y_val, baseline.predict_frame(X_val))

    test_proba = model.predict_proba(X_test.to_numpy())[:, 1]
    test_labels = predict_at_threshold(test_proba, threshold)
    test_metrics = compute_metrics(y_test, test_labels, test_proba)
    baseline_test = compute_metrics(y_test, baseline.predict_frame(X_test))

    category_table = per_category_recall(splits["test"], test_labels)
    inference = measure_inference(model, X_test, seed=seed)
    cis = {
        "val": bootstrap_metric_cis(
            y_val, val_labels, n_boot=bootstrap_iterations, seed=bootstrap_seed
        ),
        "test": bootstrap_metric_cis(
            y_test, test_labels, n_boot=bootstrap_iterations, seed=bootstrap_seed
        ),
    }

    threshold_out = {
        **threshold_payload,
        "validation_metrics": threshold_payload.get("validation_metrics", val_metrics),
    }
    evaluation: dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "threshold": threshold_out,
        "val": {"random_forest": val_metrics, "static_threshold": baseline_val},
        "test": {"random_forest": test_metrics, "static_threshold": baseline_test},
        "per_category_test": category_table.to_dict(orient="records"),
        "feature_importance": {
            f: float(v) for f, v in zip(FEATURE_ORDER, model.feature_importances_)
        },
        "inference": inference,
        "confidence_intervals": cis,
        "baseline_calibration": {
            **baseline.to_dict(),
            **(baseline_calibration or {}),
            "rf_val_fpr_matched": val_metrics["fpr"],
        },
    }

    figures_out = {
        "confusion_matrix": plot_confusion_matrix(
            y_test, test_labels, figures_dir / "confusion_matrix_test.png",
            title="Random Forest — test split",
        ),
        "roc_pr": plot_roc_pr(y_test, test_proba, figures_dir / "roc_pr_curves.png"),
        "threshold_selection": plot_threshold_selection(
            y_val, val_proba, threshold, max_fpr, figures_dir / "threshold_selection.png"
        ),
        "feature_importance": plot_feature_importance(
            model.feature_importances_, FEATURE_ORDER, figures_dir / "feature_importance.png"
        ),
        "per_category": plot_per_category_recall(
            category_table, figures_dir / "per_category_recall.png"
        ),
        "score_distribution": plot_score_distribution(
            y_test, test_proba, threshold, figures_dir / "score_distribution_test.png"
        ),
        "split_distribution": plot_split_distribution(
            prep_report["splits"], figures_dir / "split_distribution.png"
        ),
    }
    def _manifest_entry(path: Path) -> str:
        resolved = path.resolve()
        try:
            return str(resolved.relative_to(_repo_root()))
        except ValueError:  # outside the repo (e.g. tests writing to tmp_path)
            return str(resolved)

    (figures_dir / "figures_manifest.json").write_text(
        json.dumps(
            {k: _manifest_entry(v) for k, v in figures_out.items()},
            indent=2,
        ),
        encoding="utf-8",
    )

    save_table(category_table, tables_dir / "test_per_category_recall.csv")
    save_table(
        pd.DataFrame([
            {"split": k,
             **{kk: vv for kk, vv in v.items() if kk != "label_counts"},
             **{f"label_{lk}": lv for lk, lv in v["label_counts"].items()}}
            for k, v in prep_report["splits"].items()
        ]),
        tables_dir / "split_statistics.csv",
    )
    (tables_dir / "test_metrics.md").write_text(
        metrics_markdown(test_metrics, "Held-out test split — Random Forest")
        + metrics_markdown(baseline_test, "Held-out test split — static threshold baseline"),
        encoding="utf-8",
    )

    evaluation_path.parent.mkdir(parents=True, exist_ok=True)
    evaluation_path.write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    return evaluation


def main() -> None:
    """Re-evaluate a saved model: models/evaluation.json + figures + tables."""
    import joblib

    from src.config import load_config, resolve_path
    from src.data.preprocessing import load_processed
    from src.evaluation.baselines import ThresholdDetector  # lazy: avoids import cycle

    cfg = load_config("model")
    data_cfg = load_config("data")
    model_path = resolve_path(cfg["artifacts"]["model"])
    metadata_path = resolve_path(cfg["artifacts"]["metadata"])
    baseline_path = resolve_path(cfg["artifacts"]["threshold_baseline"])
    evaluation_path = resolve_path(cfg["artifacts"]["evaluation"])
    if not (model_path.exists() and metadata_path.exists()):
        raise FileNotFoundError(
            f"Missing artefacts under {model_path.parent} — run `python -m src.models.train` first"
        )

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    baseline_payload = json.loads(baseline_path.read_text(encoding="utf-8"))
    prep_report = json.loads(
        (resolve_path(data_cfg["dataset"]["paths"]["processed_dir"])
         / "preprocessing_report.json").read_text(encoding="utf-8")
    )
    baseline = ThresholdDetector(
        pps_threshold=baseline_payload["pps_threshold"],
        bps_threshold=baseline_payload["bps_threshold"],
        method=baseline_payload.get("method", "calibrated"),
    )
    threshold = float(metadata["threshold"]["value"])
    t0 = time.perf_counter()
    evaluation = evaluate_model(
        model=joblib.load(model_path),
        splits=load_processed(),
        threshold=threshold,
        threshold_payload=metadata["threshold"],
        baseline=baseline,
        baseline_calibration=baseline_payload.get("calibration"),
        prep_report=prep_report,
        figures_dir=resolve_path(cfg["evaluation"]["figures_dir"]),
        tables_dir=resolve_path(cfg["evaluation"]["tables_dir"]),
        evaluation_path=evaluation_path,
        seed=int(metadata.get("seed", 42)),
        max_fpr=float(cfg["model"].get("max_fpr", PARTIAL_AUC_MAX_FPR)),
        bootstrap_iterations=int(cfg["evaluation"].get("bootstrap_iterations", 1000)),
        bootstrap_seed=int(cfg["evaluation"].get("bootstrap_seed", 42)),
    )
    evaluation["re_evaluated_at"] = evaluation["created_at"]
    evaluation["created_at"] = metadata["created_at"]
    evaluation_path.write_text(json.dumps(evaluation, indent=2), encoding="utf-8")

    # Latency is a property of the saved model on this machine — refresh it in
    # metadata too so the two artefacts never disagree.
    metadata["inference_timing_ms"] = evaluation["inference"]
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(json.dumps({
        "evaluation_path": str(evaluation_path),
        "threshold": threshold,
        "test": evaluation["test"],
        "seconds": round(time.perf_counter() - t0, 2),
    }, indent=2, default=str))


if __name__ == "__main__":
    main()
