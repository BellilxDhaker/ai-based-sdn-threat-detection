"""Random Forest training pipeline: tuning, threshold selection, evaluation,
artifact export. Single model by course requirement.

Protocol (the test split is touched exactly once, after all choices are frozen):
  1. 3-fold stratified CV grid search on the training split, scored by PARTIAL
     ROC-AUC below max_fpr (the deployed objective, not whole-range ranking)
  2. decision threshold selected on the validation split: maximise recall
     subject to validation FPR <= max_val_fpr (safe operating point)
  3. static threshold baseline calibrated on validation to match the RF's FPR
  4. one-shot held-out test evaluation with bootstrap CIs, inference timing,
     figures and tables (shared code path with `python -m src.models.evaluate`)

Usage:
    python -m src.models.train
"""
from __future__ import annotations

import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import make_scorer, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.config import load_config, repo_root, resolve_path
from src.data.preprocessing import load_processed
from src.evaluation.baselines import calibrate_threshold
from src.features import FEATURE_ORDER, build_feature_frame, feature_spec
from src.models.evaluate import (
    best_threshold_by_f1,
    best_threshold_by_fpr_cap,
    evaluate_model,
)


def _git_commit() -> str | None:
    """HEAD hash, or None when the repo is unavailable / has no commits."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_root(),
            capture_output=True, text=True, timeout=10,
        )
        if out.returncode != 0:
            return None
        commit = out.stdout.strip()
        return commit or None
    except Exception:
        return None


def _scorer(cfg_model: dict[str, Any]):
    """Resolve the configured CV scoring into a sklearn scorer."""
    scoring = cfg_model["scoring"]
    if scoring == "partial_auc":
        max_fpr = float(cfg_model.get("max_fpr", 0.05))

        def _partial(y_true: np.ndarray, y_score: np.ndarray) -> float:
            return float(roc_auc_score(y_true, y_score, max_fpr=max_fpr))

        return make_scorer(_partial, response_method="predict_proba")
    return scoring  # plain sklearn scorer name


def _split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    X = build_feature_frame(df)
    y = df["label"].astype(int).to_numpy()
    return X, y


def _read_json(path: Path, hint: str) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found — {hint}")
    return json.loads(path.read_text(encoding="utf-8"))


def run_training() -> dict[str, Any]:
    cfg = load_config("model")
    data_cfg = load_config("data")
    seed = int(cfg["model"]["seed"])
    figures = resolve_path(cfg["evaluation"]["figures_dir"])
    tables = resolve_path(cfg["evaluation"]["tables_dir"])
    processed_dir = resolve_path(data_cfg["dataset"]["paths"]["processed_dir"])
    models_dir = resolve_path(cfg["artifacts"]["model"]).parent
    models_dir.mkdir(parents=True, exist_ok=True)

    splits = load_processed(processed_dir)
    X_train, y_train = _split_xy(splits["train"])
    print(f"[train] rows: train={len(X_train)} val={len(splits['val'])} "
          f"test={len(splits['test'])} features={X_train.shape[1]}")
    if list(X_train.columns) != FEATURE_ORDER:
        raise ValueError(
            f"Feature order drift: matrix={list(X_train.columns)} code={FEATURE_ORDER}"
        )
    # The forest is fitted on plain arrays: the controller scores single rows as
    # lists, and fitting/inferring with the same container type avoids
    # sklearn feature-name warnings on the hot path.
    Xtr = X_train.to_numpy()

    # ---------------- 1. hyper-parameter tuning (training split) ----------- #
    base = RandomForestClassifier(random_state=seed, n_jobs=1)
    search = GridSearchCV(
        base,
        param_grid=cfg["model"]["grid"],
        cv=StratifiedKFold(
            n_splits=int(cfg["model"]["cv_folds"]), shuffle=True, random_state=seed
        ),
        scoring=_scorer(cfg["model"]),
        n_jobs=int(cfg["model"]["n_jobs"]),
        refit=True,
        return_train_score=False,
        verbose=1,
    )
    t0 = time.perf_counter()
    search.fit(Xtr, y_train)
    tune_seconds = time.perf_counter() - t0
    model: RandomForestClassifier = search.best_estimator_
    # Production inference parallelises across trees (single-flow latency).
    model.n_jobs = -1
    print(f"[train] best params: {search.best_params_} "
          f"CV {cfg['model']['scoring']}={search.best_score_:.4f} ({tune_seconds:.1f}s)")

    cv_table = pd.DataFrame(search.cv_results_)[
        ["params", "mean_test_score", "std_test_score", "mean_fit_time", "rank_test_score"]
    ]
    cv_table.to_csv(tables / "cv_results.csv", index=False)

    # ---------------- 2. threshold on validation --------------------------- #
    X_val, y_val = _split_xy(splits["val"])
    val_proba = model.predict_proba(X_val.to_numpy())[:, 1]
    tcfg = cfg["model"]["threshold"]
    strategy = tcfg["strategy"]
    if strategy == "fpr_constrained":
        threshold, val_metrics = best_threshold_by_fpr_cap(
            y_val, val_proba, float(tcfg["max_val_fpr"])
        )
    elif strategy == "f1_on_validation":
        threshold, val_metrics = best_threshold_by_f1(y_val, val_proba)
    else:
        from src.models.evaluate import compute_metrics, predict_at_threshold

        threshold = float(tcfg["fixed_value"])
        val_metrics = compute_metrics(y_val, predict_at_threshold(val_proba, threshold), val_proba)
    auxiliary: dict[str, Any] = {}
    if tcfg.get("also_report_f1_optimal") and strategy != "f1_on_validation":
        f1_t, f1_m = best_threshold_by_f1(y_val, val_proba)
        auxiliary = {"f1_optimal": {"threshold": f1_t, "validation_metrics": f1_m}}
    print(f"[train] threshold={threshold:.4f} (strategy={strategy}) "
          f"val F1={val_metrics['f1']:.4f} FPR={val_metrics['fpr']:.4f} "
          f"recall={val_metrics['recall']:.4f}")

    # ---------------- 3. static baseline calibrated to the same FPR -------- #
    baseline, baseline_calibration = calibrate_threshold(
        X_val, y_val, X_train, y_train, target_fpr=val_metrics["fpr"]
    )
    print(f"[train] static baseline: {baseline.to_dict()} "
          f"target FPR={baseline_calibration['achieved_val_fpr']:.4f} "
          f"recall={baseline_calibration['achieved_val_recall']:.4f}")

    # ---------------- 4-6. held-out evaluation, artefacts, figures --------- #
    raw_manifest = _read_json(
        resolve_path(data_cfg["dataset"]["paths"]["raw_dir"]) / "manifest.json",
        "run `python -m src.data.preprocessing` first",
    )
    prep_report = _read_json(
        processed_dir / "preprocessing_report.json",
        "run `python -m src.data.preprocessing` first",
    )
    dataset_info = {
        "name": data_cfg["dataset"]["name"],
        "citation": data_cfg["dataset"]["citation"],
        "official_page": data_cfg["dataset"]["official_page"],
        "sources": raw_manifest.get("files", {}),
        "split_rows": {k: v["rows"] for k, v in prep_report["splits"].items()},
        "preprocessing_report": str(
            (processed_dir / "preprocessing_report.json").relative_to(repo_root())
        ),
    }
    threshold_payload = {
        "strategy": strategy,
        "value": float(threshold),
        "selected_on": "validation",
        "max_val_fpr": tcfg.get("max_val_fpr") if strategy == "fpr_constrained" else None,
        "validation_metrics": val_metrics,
        "auxiliary": auxiliary,
    }
    evaluation = evaluate_model(
        model=model,
        splits=splits,
        threshold=float(threshold),
        threshold_payload=threshold_payload,
        baseline=baseline,
        baseline_calibration=baseline_calibration,
        prep_report=prep_report,
        figures_dir=figures,
        tables_dir=tables,
        evaluation_path=resolve_path(cfg["artifacts"]["evaluation"]),
        seed=seed,
        max_fpr=float(cfg["model"].get("max_fpr", 0.05)),
        bootstrap_iterations=int(cfg["evaluation"].get("bootstrap_iterations", 1000)),
        bootstrap_seed=int(cfg["evaluation"].get("bootstrap_seed", 42)),
    )
    test_metrics = evaluation["test"]["random_forest"]
    print(f"[train] test: F1={test_metrics['f1']:.4f} recall={test_metrics['recall']:.4f} "
          f"FPR={test_metrics['fpr']:.4f} AUC={test_metrics['roc_auc']:.4f} "
          f"pAUC@{cfg['model'].get('max_fpr', 0.05)}={test_metrics['partial_auc']:.4f}")

    (models_dir / "feature_spec.json").write_text(
        json.dumps(feature_spec(dataset_info), indent=2), encoding="utf-8"
    )
    metadata = {
        "created_at": evaluation["created_at"],
        "model_type": "sklearn.ensemble.RandomForestClassifier",
        "seed": seed,
        "library_versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
        },
        "feature_order": list(FEATURE_ORDER),
        "best_params": {k: (None if v is None else v) for k, v in search.best_params_.items()},
        "tuning": {
            "cv_folds": int(cfg["model"]["cv_folds"]),
            "scoring": cfg["model"]["scoring"],
            "max_fpr": float(cfg["model"].get("max_fpr", 0.05)),
            "best_cv_score": float(search.best_score_),
            "grid_size": int(len(search.cv_results_["params"])),
            "tuning_seconds": round(tune_seconds, 2),
            "results_table": "reports/tables/cv_results.csv",
        },
        "threshold": threshold_payload,
        "dataset": dataset_info,
        "split_assignments": "data/processed/split_assignments.csv",
        "git_commit": _git_commit(),
        "inference_timing_ms": evaluation["inference"],
    }
    (models_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    joblib.dump(model, resolve_path(cfg["artifacts"]["model"]), compress=3)
    baseline_payload = {
        **baseline.to_dict(),
        "calibration": baseline_calibration,
        "matched_random_forest_val_fpr": val_metrics["fpr"],
        "validation_metrics": evaluation["val"]["static_threshold"],
    }
    resolve_path(cfg["artifacts"]["threshold_baseline"]).write_text(
        json.dumps(baseline_payload, indent=2), encoding="utf-8"
    )

    summary = {
        "best_params": metadata["best_params"],
        "cv_best_score": metadata["tuning"]["best_cv_score"],
        "grid_size": metadata["tuning"]["grid_size"],
        "threshold": threshold,
        "test": {k: test_metrics[k] for k in
                 ["accuracy", "precision", "recall", "f1", "fpr", "roc_auc", "partial_auc"]},
        "test_fpr_ci": evaluation["confidence_intervals"]["test"]["fpr"],
        "baseline_test": {k: evaluation["test"]["static_threshold"][k] for k in
                          ["accuracy", "precision", "recall", "f1", "fpr"]},
        "artifacts": [str(p) for p in [
            resolve_path(cfg["artifacts"]["model"]),
            resolve_path(cfg["artifacts"]["feature_spec"]),
            resolve_path(cfg["artifacts"]["metadata"]),
            resolve_path(cfg["artifacts"]["evaluation"]),
            resolve_path(cfg["artifacts"]["threshold_baseline"]),
        ]],
    }
    return summary


def main() -> None:
    summary = run_training()
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
