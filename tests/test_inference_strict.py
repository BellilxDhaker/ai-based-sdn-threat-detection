"""ModelBundle strict-loading and config-isolation tests (no trained model needed)."""
from __future__ import annotations

import json

import joblib
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.config import load_config
from src.models.inference import ModelBundle


def _touch_bundle(tmp_path, *, with_metadata=True, with_spec=True, metadata=None):
    model_path = tmp_path / "model.joblib"
    metadata_path = tmp_path / "metadata.json"
    spec_path = tmp_path / "feature_spec.json"
    model = RandomForestClassifier(n_estimators=5, random_state=0).fit(
        [[0.0], [1.0]], [0, 1]
    )
    joblib.dump(model, model_path)
    if with_metadata:
        payload = metadata if metadata is not None else {
            "threshold": {"value": 0.71},
            "feature_order": ["dur", "spkts", "dpkts", "sbytes", "dbytes",
                              "sload", "dload", "rate", "smean", "dmean",
                              "is_tcp", "is_udp"],
        }
        metadata_path.write_text(json.dumps(payload), encoding="utf-8")
    if with_spec:
        spec_path.write_text(json.dumps({
            "feature_order": ["dur", "spkts", "dpkts", "sbytes", "dbytes",
                              "sload", "dload", "rate", "smean", "dmean",
                              "is_tcp", "is_udp"],
        }), encoding="utf-8")
    return model_path, metadata_path, spec_path


def test_load_missing_model_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="src.models.train"):
        ModelBundle.load(
            model_path=tmp_path / "absent.joblib",
            metadata_path=tmp_path / "m.json",
            spec_path=tmp_path / "s.json",
        )


def test_load_missing_metadata_raises(tmp_path):
    model_path, metadata_path, spec_path = _touch_bundle(
        tmp_path, with_metadata=False
    )
    with pytest.raises(FileNotFoundError, match="incomplete"):
        ModelBundle.load(model_path=model_path, metadata_path=metadata_path,
                         spec_path=spec_path)


def test_load_missing_spec_raises(tmp_path):
    model_path, metadata_path, spec_path = _touch_bundle(tmp_path, with_spec=False)
    with pytest.raises(FileNotFoundError, match="incomplete"):
        ModelBundle.load(model_path=model_path, metadata_path=metadata_path,
                         spec_path=spec_path)


def test_load_corrupt_metadata_raises(tmp_path):
    model_path, metadata_path, spec_path = _touch_bundle(tmp_path)
    metadata_path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt"):
        ModelBundle.load(model_path=model_path, metadata_path=metadata_path,
                         spec_path=spec_path)


def test_load_missing_threshold_raises(tmp_path):
    model_path, metadata_path, spec_path = _touch_bundle(
        tmp_path, metadata={"feature_order": ["dur"]}
    )
    with pytest.raises(ValueError, match="threshold"):
        ModelBundle.load(model_path=model_path, metadata_path=metadata_path,
                         spec_path=spec_path)


def test_load_missing_feature_order_raises(tmp_path):
    model_path, metadata_path, spec_path = _touch_bundle(
        tmp_path, metadata={"threshold": {"value": 0.5}}
    )
    spec_path.write_text(json.dumps({}), encoding="utf-8")
    with pytest.raises(ValueError, match="feature_order"):
        ModelBundle.load(model_path=model_path, metadata_path=metadata_path,
                         spec_path=spec_path)


def test_load_sets_threshold_from_metadata(tmp_path):
    model_path, metadata_path, spec_path = _touch_bundle(
        tmp_path, metadata={
            "threshold": {"value": 0.7148},
            "feature_order": ["dur", "spkts", "dpkts", "sbytes", "dbytes",
                              "sload", "dload", "rate", "smean", "dmean",
                              "is_tcp", "is_udp"],
        }
    )
    bundle = ModelBundle.load(model_path=model_path, metadata_path=metadata_path,
                              spec_path=spec_path)
    assert bundle.threshold == pytest.approx(0.7148)


def test_load_config_returns_independent_copies():
    a = load_config("model")
    b = load_config("model")
    assert a == b and a is not b
    a["model"]["seed"] = 999999
    assert load_config("model")["model"]["seed"] == 42
