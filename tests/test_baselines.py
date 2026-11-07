"""Baseline detector tests (static rate/load thresholds)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.baselines import (
    RATE_FEATURE,
    ThresholdDetector,
    calibrate_threshold,
    evaluate_detector,
)
from src.features import FEATURE_ORDER


def _frame(rate: float, sload: float, n: int = 1) -> pd.DataFrame:
    row = {f: 0.0 for f in FEATURE_ORDER}
    row[RATE_FEATURE] = rate
    row["sload"] = sload
    return pd.DataFrame([row] * n)


def test_threshold_detector_rules():
    det = ThresholdDetector(pps_threshold=100.0, bps_threshold=1e6)
    X = pd.concat([
        _frame(rate=50, sload=1e5),      # below both -> normal
        _frame(rate=200, sload=1e5),     # rate hit
        _frame(rate=50, sload=5e6),      # load hit
        _frame(rate=200, sload=5e6),     # both
    ], ignore_index=True)
    assert list(det.predict_frame(X)) == [0, 1, 1, 1]
    d = det.to_dict()
    assert d["pps_threshold"] == 100.0 and d["method"] == "fixed"


def test_calibrate_threshold_hits_target_fpr():
    rng = np.random.default_rng(0)
    n_norm, n_atk = 2000, 200
    rate = np.concatenate([rng.normal(10, 2, n_norm), rng.normal(5000, 500, n_atk)])
    load = np.concatenate([rng.normal(1e4, 1e3, n_norm), rng.normal(1e8, 1e7, n_atk)])
    y = np.array([0] * n_norm + [1] * n_atk)
    X = pd.DataFrame({f: np.zeros(len(y)) for f in FEATURE_ORDER})
    X[RATE_FEATURE] = rate
    X["sload"] = load

    det, record = calibrate_threshold(X, y, X, y, target_fpr=0.05)
    assert det.method == "calibrated"
    metrics = evaluate_detector(det, X, y)
    assert abs(metrics["fpr"] - 0.05) <= 0.02
    assert metrics["recall"] > 0.9          # separable synthetic data
    assert record["target_fpr"] == 0.05
