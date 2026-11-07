"""Tests for metrics, threshold sweeps, bootstrap CIs, plots and evaluate_model."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.evaluation.baselines import ThresholdDetector
from src.models.evaluate import (
    best_threshold_by_f1,
    best_threshold_by_fpr_cap,
    bootstrap_metric_cis,
    compute_metrics,
    evaluate_model,
    measure_inference,
    metrics_markdown,
    per_category_recall,
    plot_confusion_matrix,
    plot_roc_pr,
    plot_threshold_selection,
    predict_at_threshold,
)


def _toy_scores(n: int = 400, seed: int = 0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n)
    scores = np.where(y == 1, rng.uniform(0.5, 1.0, n), rng.uniform(0.0, 0.5, n))
    return y, scores


def test_compute_metrics_confusion_and_rates():
    y_true = [0, 0, 1, 1, 0, 1]
    y_pred = [0, 1, 1, 1, 0, 0]
    m = compute_metrics(y_true, y_pred, partial_auc_max_fpr=None)
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (2, 1, 1, 2)
    assert m["fpr"] == pytest.approx(1 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["support"] == 6


def test_compute_metrics_includes_partial_auc():
    y, scores = _toy_scores()
    m = compute_metrics(y, (scores >= 0.5).astype(int), scores)
    from sklearn.metrics import roc_auc_score

    assert m["roc_auc"] == pytest.approx(roc_auc_score(y, scores))
    assert m["partial_auc"] == pytest.approx(
        roc_auc_score(y, scores, max_fpr=0.05)
    )
    assert 0.0 <= m["partial_auc"] <= 1.0


def test_compute_metrics_without_scores_has_null_auc():
    m = compute_metrics([0, 1, 0], [0, 1, 0])
    assert m["roc_auc"] is None and m["avg_precision"] is None


def test_threshold_by_fpr_cap_respects_cap():
    y, scores = _toy_scores(n=1000, seed=3)
    t, m = best_threshold_by_fpr_cap(y, scores, max_fpr=0.05)
    assert m["fpr"] <= 0.05
    assert 0.0 <= t <= 1.0
    # higher cap cannot give lower recall
    _, m_loose = best_threshold_by_fpr_cap(y, scores, max_fpr=0.20)
    assert m_loose["recall"] >= m["recall"]


def test_threshold_by_f1_returns_valid_pair():
    y, scores = _toy_scores(n=600, seed=5)
    t, m = best_threshold_by_f1(y, scores)
    assert 0.0 <= t <= 1.0
    assert m["f1"] == pytest.approx(
        compute_metrics(y, predict_at_threshold(scores, t))["f1"]
    )


def test_threshold_by_f1_rejects_empty_scores():
    with pytest.raises(RuntimeError, match="empty"):
        best_threshold_by_f1([0, 1], [])


def test_bootstrap_cis_bracket_point_estimate():
    y, scores = _toy_scores(n=800, seed=7)
    preds = (scores >= 0.5).astype(int)
    cis = bootstrap_metric_cis(y, preds, n_boot=200, seed=1)
    assert set(cis) == {"precision", "recall", "f1", "fpr"}
    for stats in cis.values():
        assert stats["ci_low"] <= stats["point"] <= stats["ci_high"]
        assert stats["n_boot"] == 200


def test_per_category_recall_normal_is_specificity():
    df = pd.DataFrame({
        "label": [0, 0, 1, 1],
        "attack_cat": ["Normal", "Normal", "DoS", "DoS"],
    })
    table = per_category_recall(df, y_pred=[0, 1, 1, 0])
    normal = table[table["category"] == "Normal"].iloc[0]
    dos = table[table["category"] == "DoS"].iloc[0]
    assert normal["metric"].startswith("specificity")
    assert normal["recall"] == pytest.approx(0.5)
    assert dos["recall"] == pytest.approx(0.5)


def test_metrics_markdown_lists_partial_auc():
    y, scores = _toy_scores(n=200, seed=2)
    md = metrics_markdown(
        compute_metrics(y, predict_at_threshold(scores, 0.5), scores), "T"
    )
    assert "partial_auc" in md and "| f1 |" in md


def test_plot_helpers_write_files(tmp_path):
    y, scores = _toy_scores(n=200, seed=4)
    preds = predict_at_threshold(scores, 0.5)
    p1 = plot_confusion_matrix(y, preds, tmp_path / "cm.png")
    p2 = plot_roc_pr(y, scores, tmp_path / "roc.png")
    p3 = plot_threshold_selection(y, scores, 0.5, 0.05, tmp_path / "thr.png")
    for p in (p1, p2, p3):
        assert p.exists() and p.stat().st_size > 0


def test_measure_inference_shape():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(60, 4)), columns=list("abcd"))
    model = RandomForestClassifier(n_estimators=10, random_state=0).fit(
        X.to_numpy(), rng.integers(0, 2, 60)
    )
    out = measure_inference(model, X, n_single=20, seed=0)
    assert out["single_flow_ms"]["samples"] == 20
    assert out["batch_size"] == 60
    assert out["batch_us_per_flow"] > 0


def _synthetic_dataset(n: int = 300, seed: int = 0):
    """Rows with UNW-NB15-style primitives plus a label correlated with spkts."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n)
    df = pd.DataFrame({
        "dur": rng.uniform(0.1, 10.0, n),
        "spkts": rng.integers(1, 60, n) + y * 40,
        "dpkts": rng.integers(0, 30, n),
        "sbytes": rng.uniform(60, 4000.0, n) + y * 3000,
        "dbytes": rng.uniform(60, 2000.0, n),
        "proto": np.where(rng.random(n) < 0.5, "tcp", "udp"),
        "label": y,
        "attack_cat": np.where(y == 1, "DoS", "Normal"),
    })
    return df


def test_evaluate_model_end_to_end(tmp_path):
    """Full export path: metrics, figures, tables, evaluation.json."""
    from src.features import build_feature_frame

    splits = {
        "train": _synthetic_dataset(300, seed=1),
        "val": _synthetic_dataset(120, seed=2),
        "test": _synthetic_dataset(150, seed=3),
    }
    Xtr = build_feature_frame(splits["train"])
    model = RandomForestClassifier(n_estimators=25, random_state=0, n_jobs=1)
    model.fit(Xtr.to_numpy(), splits["train"]["label"].to_numpy())

    baseline = ThresholdDetector(pps_threshold=10.0, bps_threshold=10.0, method="calibrated")
    prep_report = {
        "splits": {
            name: {"rows": len(df),
                   "label_counts": {str(k): int(v) for k, v in
                                    df["label"].value_counts().items()},
                   "attack_ratio": float(df["label"].mean())}
            for name, df in splits.items()
        }
    }
    figures = tmp_path / "figures"
    tables = tmp_path / "tables"
    evaluation_path = tmp_path / "evaluation.json"

    evaluation = evaluate_model(
        model=model,
        splits=splits,
        threshold=0.5,
        threshold_payload={"strategy": "fpr_constrained", "value": 0.5,
                           "selected_on": "validation", "max_val_fpr": 0.05,
                           "validation_metrics": None, "auxiliary": {}},
        baseline=baseline,
        baseline_calibration={"target_fpr": 0.05},
        prep_report=prep_report,
        figures_dir=figures,
        tables_dir=tables,
        evaluation_path=evaluation_path,
        seed=0,
        bootstrap_iterations=50,
        bootstrap_seed=0,
    )

    assert evaluation_path.exists()
    on_disk = json.loads(evaluation_path.read_text(encoding="utf-8"))
    assert on_disk["test"]["random_forest"]["f1"] == pytest.approx(
        evaluation["test"]["random_forest"]["f1"]
    )
    assert "confidence_intervals" in evaluation
    assert set(evaluation["confidence_intervals"]) == {"val", "test"}
    assert evaluation["baseline_calibration"]["target_fpr"] == 0.05
    assert (figures / "threshold_selection.png").exists()
    assert (figures / "roc_pr_curves.png").exists()
    assert (figures / "figures_manifest.json").exists()
    assert (tables / "test_metrics.md").exists()
    assert (tables / "test_per_category_recall.csv").exists()
    assert evaluation["inference"]["batch_size"] == len(splits["test"])


def test_evaluate_cli_missing_artefacts(tmp_path, monkeypatch):
    """CLI fails with an actionable error when the model bundle is absent."""
    import src.config as config_mod

    monkeypatch.setattr(
        config_mod, "resolve_path",
        lambda rel: tmp_path / Path(str(rel)).name,
    )
    from src.models import evaluate as evaluate_mod

    with pytest.raises(FileNotFoundError, match="src.models.train"):
        evaluate_mod.main()
