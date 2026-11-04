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
