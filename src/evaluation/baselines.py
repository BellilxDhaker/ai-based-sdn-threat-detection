"""Static / threshold-based detection baselines (no machine learning).

The baseline flags a flow when its packet rate OR bit rate exceeds calibrated
thresholds. Candidate thresholds are drawn from the normal traffic of the
TRAINING split and scored on the VALIDATION split, selecting the pair whose
validation FPR is closest to the Random Forest's — so the two detectors are
compared at operating points with equal FPR (fair comparison).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.models.evaluate import compute_metrics

RATE_FEATURE = "rate"        # packets per second
LOAD_FEATURE = "sload"       # bits per second


@dataclass
class ThresholdDetector:
    """attack := rate > pps_threshold OR sload > bps_threshold."""

    pps_threshold: float
    bps_threshold: float
    method: str = "fixed"

    def predict_frame(self, X: pd.DataFrame) -> np.ndarray:
        hit_rate = X[RATE_FEATURE].to_numpy() > self.pps_threshold
        hit_load = X[LOAD_FEATURE].to_numpy() > self.bps_threshold
        return (hit_rate | hit_load).astype(int)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "static_rate_threshold",
            "pps_threshold": float(self.pps_threshold),
            "bps_threshold": float(self.bps_threshold),
            "rule": f"{RATE_FEATURE} > pps_threshold OR {LOAD_FEATURE} > bps_threshold",
            "method": self.method,
        }


def _candidate_values(series: pd.Series) -> np.ndarray:
    return np.unique(np.quantile(series.to_numpy(dtype=float), np.linspace(0.90, 0.999, 15)))


def calibrate_threshold(
    X_val: pd.DataFrame,
    y_val: Sequence[int],
    X_ref: pd.DataFrame,
    y_ref: Sequence[int],
    target_fpr: float,
) -> tuple[ThresholdDetector, dict[str, Any]]:
    """Pick (pps, bps) thresholds whose validation FPR is closest to ``target_fpr``.

    Candidates are drawn from the *normal* traffic quantiles of the training
    reference set; ties are broken by attack recall (best detection at equal FPR).
    Returns ``(detector, calibration_record)``.
    """
    y_val = np.asarray(y_val, dtype=int)
    y_ref = np.asarray(y_ref, dtype=int)
    ref_normal = X_ref[y_ref == 0]
    pps_cands = _candidate_values(ref_normal[RATE_FEATURE])
    bps_cands = _candidate_values(ref_normal[LOAD_FEATURE])

    best: tuple[float, float, float, float] | None = None  # (|dfpr|, -recall, pps, bps)
    for pps in pps_cands:
        for bps in bps_cands:
            det = ThresholdDetector(float(pps), float(bps), method="calibrated")
            m = compute_metrics(y_val, det.predict_frame(X_val))
            score = (abs(m["fpr"] - target_fpr), -m["recall"])
            if best is None or score < best[:2]:
                best = (score[0], score[1], float(pps), float(bps))

    if best is None:
        raise RuntimeError(
            "Baseline calibration produced no candidates — check the training "
            "normal-traffic quantiles (rate/sload columns)"
        )
    det = ThresholdDetector(best[2], best[3], method="calibrated")
    m = compute_metrics(y_val, det.predict_frame(X_val))
    det_calibration = {
        "target_fpr": float(target_fpr),
        "achieved_val_fpr": m["fpr"],
        "achieved_val_recall": m["recall"],
    }
    return det, det_calibration


def evaluate_detector(
    det: ThresholdDetector, X: pd.DataFrame, y: Sequence[int]
) -> dict[str, Any]:
    return compute_metrics(np.asarray(y, int), det.predict_frame(X))
