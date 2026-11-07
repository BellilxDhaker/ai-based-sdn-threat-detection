"""Raw schema validation tests on synthetic frames."""
from __future__ import annotations

import pandas as pd
import pytest

from src.data.schema import REQUIRED_COLUMNS, SchemaError, validate_raw_schema


def test_schema_validation_catches_wrong_partition():
    base = {c: 0 for c in REQUIRED_COLUMNS}
    base.update({"dur": 1.0, "proto": "tcp", "service": "-", "state": "FIN",
                 "attack_cat": "Normal", "label": 0})
    df = pd.DataFrame([base])
    with pytest.raises(SchemaError, match="expected 175341 rows"):
        validate_raw_schema(df, partition="train", expected_rows=175341)
    with pytest.raises(SchemaError, match="label counts"):
        validate_raw_schema(df, partition="train", expected_label_counts={0: 1, 1: 5})
    with pytest.raises(SchemaError, match="missing required columns"):
        validate_raw_schema(pd.DataFrame([{"dur": 1.0}]), partition="train")
    summary = validate_raw_schema(df, partition="train")
    assert summary["label_counts"] == {0: 1}
