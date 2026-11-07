"""ModelBundle tests against the real trained artefacts (skipped if absent)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import resolve_path
from src.features import FEATURE_ORDER, build_feature_vector, FlowPrimitives
from src.models.inference import ModelBundle

MODEL_PATH = resolve_path("models/rf_model.joblib")

pytestmark = pytest.mark.skipif(
    not MODEL_PATH.exists(),
    reason="models/rf_model.joblib missing — run python -m src.models.train",
)


def _synthetic_frame(n: int = 8) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = []
    for i in range(n):
        dur = float(rng.uniform(0.1, 5.0))
        spkts = int(rng.integers(4, 500))
        dpkts = int(rng.integers(0, 200))
        sbytes = float(spkts * rng.uniform(60, 700))
        dbytes = float(dpkts * rng.uniform(60, 700))
        vec = build_feature_vector(FlowPrimitives(
            dur=dur, spkts=spkts, dpkts=dpkts, sbytes=sbytes, dbytes=dbytes,
            proto="udp" if i % 2 else "tcp",
        ))
        rows.append(vec)
    return pd.DataFrame(rows, columns=FEATURE_ORDER)


def test_bundle_loads_with_contract():
    bundle = ModelBundle.load()
    assert bundle.feature_order == FEATURE_ORDER
    assert 0.0 < bundle.threshold < 1.0
    assert bundle.metadata.get("threshold", {}).get("value") == pytest.approx(bundle.threshold)


def test_single_and_batch_predictions_agree():
    bundle = ModelBundle.load()
    X = _synthetic_frame()
    labels_batch, proba_batch = bundle.predict_frame(X)
    singles = [bundle.predict_vector(row) for _, row in X.iterrows()]
    for i, pred in enumerate(singles):
        assert pred.proba == pytest.approx(proba_batch[i], rel=1e-9)
        assert pred.label == int(labels_batch[i])
        assert pred.threshold == bundle.threshold
        assert pred.latency_ms >= 0.0


def test_batch_matrix_matches_manual_order():
    bundle = ModelBundle.load()
    X = _synthetic_frame(4)
    proba = bundle.model.predict_proba(X[FEATURE_ORDER].to_numpy())[:, 1]
    labels, proba2 = bundle.predict_frame(X[FEATURE_ORDER])
    assert np.allclose(proba, proba2)
    assert list(labels) == [int(p >= bundle.threshold) for p in proba2]


def test_feature_order_drift_is_rejected():
    with pytest.raises(ValueError, match="Feature order mismatch"):
        ModelBundle(model=None, threshold=0.5, feature_order=list(reversed(FEATURE_ORDER)))


def test_primitives_prediction_path():
    bundle = ModelBundle.load()
    pred = bundle.predict_primitives(FlowPrimitives(1.0, 10, 5, 600.0, 300.0, "tcp"))
    vec = build_feature_vector(FlowPrimitives(1.0, 10, 5, 600.0, 300.0, "tcp"))
    assert pred.proba == pytest.approx(bundle.predict_vector(vec).proba, rel=1e-12)
