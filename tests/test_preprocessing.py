"""Preprocessing tests on synthetic frames (no dataset download required)."""
from __future__ import annotations

import pandas as pd
import pytest

from src.data.preprocessing import (
    _with_row_ids,
    clean_partition,
    drop_cross_split_leakage,
)
CFG = {
    "preprocessing": {
        "drop_within_split_duplicates": True,
        "drop_cross_split_leakage": True,
        "val_fraction": 0.2,
        "seed": 42,
    }
}


def _rows(rows):
    return pd.DataFrame(rows)


def test_clean_removes_conflicts_duplicates_and_nans():
    df = _rows([
        # normal cluster (duplicated twice)
        {"id": 1, "dur": 1.0, "spkts": 2, "dpkts": 2, "sbytes": 100, "dbytes": 100,
         "proto": "tcp", "service": "-", "state": "FIN", "attack_cat": "Normal", "label": 0},
        {"id": 2, "dur": 1.0, "spkts": 2, "dpkts": 2, "sbytes": 100, "dbytes": 100,
         "proto": "tcp", "service": "-", "state": "FIN", "attack_cat": "Normal", "label": 0},
        # label conflict: identical features, contradictory labels
        {"id": 3, "dur": 9.0, "spkts": 9, "dpkts": 9, "sbytes": 900, "dbytes": 900,
         "proto": "udp", "service": "-", "state": "INT", "attack_cat": "Normal", "label": 0},
        {"id": 4, "dur": 9.0, "spkts": 9, "dpkts": 9, "sbytes": 900, "dbytes": 900,
         "proto": "udp", "service": "-", "state": "INT", "attack_cat": "DoS", "label": 1},
        # NaN row
        {"id": 5, "dur": None, "spkts": 1, "dpkts": 1, "sbytes": 10, "dbytes": 10,
         "proto": "udp", "service": "-", "state": "FIN", "attack_cat": "Normal", "label": 0},
    ])
    out, stats = clean_partition(df, "train", CFG)
    assert len(out) == 1
    assert stats["dropped_label_conflict_rows"] == 2
    assert stats["dropped_within_split_duplicates"] == 1
    assert stats["dropped_missing_rows"] == 1
    assert list(out["id"]) == [1]


def test_clean_keeps_conflicts_when_duplicates_disabled():
    cfg = {"preprocessing": {**CFG["preprocessing"], "drop_within_split_duplicates": False}}
    df = _rows([
        {"id": 1, "dur": 1.0, "spkts": 2, "dpkts": 2, "sbytes": 100, "dbytes": 100,
         "proto": "tcp", "service": "-", "state": "FIN", "attack_cat": "Normal", "label": 0},
        {"id": 2, "dur": 1.0, "spkts": 2, "dpkts": 2, "sbytes": 100, "dbytes": 100,
         "proto": "tcp", "service": "-", "state": "FIN", "attack_cat": "Normal", "label": 0},
    ])
    out, stats = clean_partition(df, "train", cfg)
    assert len(out) == 2
    assert stats["dropped_within_split_duplicates"] == 0


def test_clean_deduplicates_in_model_space_not_raw_space():
    """Rows identical to the classifier but differing in unused raw columns collapse."""
    df = _rows([
        # same 12 model features (dur/spkts/.../proto) but different sttl/service
        {"id": 1, "dur": 1.0, "spkts": 2, "dpkts": 2, "sbytes": 100, "dbytes": 100,
         "proto": "tcp", "service": "-", "state": "FIN", "sttl": 31,
         "attack_cat": "Normal", "label": 0},
        {"id": 2, "dur": 1.0, "spkts": 2, "dpkts": 2, "sbytes": 100, "dbytes": 100,
         "proto": "tcp", "service": "http", "state": "FIN", "sttl": 254,
         "attack_cat": "Normal", "label": 0},
    ])
    out, stats = clean_partition(df, "train", CFG)
    assert len(out) == 1
    assert stats["dropped_within_split_duplicates"] == 1


def test_clean_detects_label_conflicts_in_model_space():
    """Contradictory labels for identical model inputs are removed even with different raw columns."""
    df = _rows([
        {"id": 1, "dur": 2.0, "spkts": 4, "dpkts": 3, "sbytes": 200, "dbytes": 150,
         "proto": "udp", "service": "-", "state": "INT", "sttl": 31,
         "attack_cat": "Normal", "label": 0},
        {"id": 2, "dur": 2.0, "spkts": 4, "dpkts": 3, "sbytes": 200, "dbytes": 150,
         "proto": "udp", "service": "dns", "state": "INT", "sttl": 254,
         "attack_cat": "Fuzzers", "label": 1},
    ])
    out, stats = clean_partition(df, "train", CFG)
    assert len(out) == 0
    assert stats["dropped_label_conflict_rows"] == 2


def test_inf_rows_not_double_counted():
    df = _rows([
        {"id": 1, "dur": float("inf"), "spkts": 2, "dpkts": 2, "sbytes": 100, "dbytes": 100,
         "proto": "tcp", "service": "-", "state": "FIN", "attack_cat": "Normal", "label": 0},
        {"id": 2, "dur": None, "spkts": 2, "dpkts": 2, "sbytes": 100, "dbytes": 100,
         "proto": "tcp", "service": "-", "state": "FIN", "attack_cat": "Normal", "label": 0},
    ])
    out, stats = clean_partition(df, "train", CFG)
    assert len(out) == 0
    assert stats["dropped_non_finite_rows"] == 1
    assert stats["dropped_missing_rows"] == 1
    assert stats["dropped_rows_total_cleaning"] == 2
    assert (stats["dropped_non_finite_rows"] + stats["dropped_missing_rows"]
            == stats["dropped_rows_total_cleaning"])


def test_cross_split_leakage_removed():
    train = _rows([
        {"id": 1, "dur": 1.0, "spkts": 2, "dpkts": 2, "sbytes": 100, "dbytes": 100,
         "proto": "tcp", "service": "-", "state": "FIN", "attack_cat": "Normal", "label": 0},
    ])
    test = _rows([
        # same signature as train -> leakage
        {"id": 10, "dur": 1.0, "spkts": 2, "dpkts": 2, "sbytes": 100, "dbytes": 100,
         "proto": "tcp", "service": "-", "state": "FIN", "attack_cat": "DoS", "label": 1},
        # new signature -> kept
        {"id": 11, "dur": 5.0, "spkts": 8, "dpkts": 1, "sbytes": 400, "dbytes": 50,
         "proto": "udp", "service": "-", "state": "INT", "attack_cat": "DoS", "label": 1},
    ])
    tr, te, n = drop_cross_split_leakage(train, test, CFG)
    assert n == 1
    assert list(te["id"]) == [11]
    assert len(tr) == 1


def test_cross_split_leakage_detected_in_model_space():
    """Raw-different but model-identical test rows are still removed."""
    train = _rows([
        {"id": 1, "dur": 1.0, "spkts": 2, "dpkts": 2, "sbytes": 100, "dbytes": 100,
         "proto": "tcp", "service": "-", "state": "FIN", "sttl": 31,
         "attack_cat": "Normal", "label": 0},
    ])
    test = _rows([
        {"id": 10, "dur": 1.0, "spkts": 2, "dpkts": 2, "sbytes": 100, "dbytes": 100,
         "proto": "tcp", "service": "ssh", "state": "FIN", "sttl": 254,
         "attack_cat": "Exploits", "label": 1},
    ])
    _, te, n = drop_cross_split_leakage(train, test, CFG)
    assert n == 1 and len(te) == 0


def test_cross_split_leakage_can_be_disabled():
    cfg = {"preprocessing": {**CFG["preprocessing"], "drop_cross_split_leakage": False}}
    train = _rows([
        {"id": 1, "dur": 1.0, "spkts": 2, "dpkts": 2, "sbytes": 100, "dbytes": 100,
         "proto": "tcp", "service": "-", "state": "FIN", "attack_cat": "Normal", "label": 0},
    ])
    test = train.copy()
    _, te, n = drop_cross_split_leakage(train, test, cfg)
    assert n == 1 and len(te) == 1      # counted but retained


def test_row_ids():
    df = _rows([{"id": 5, "label": 0}, {"id": 6, "label": 1}])
    out = _with_row_ids(df, "val")
    assert list(out["row_id"]) == ["val:5", "val:6"]
    df2 = df.drop(columns="id")
    out2 = _with_row_ids(df2, "test")
    assert list(out2["row_id"]) == ["test:1", "test:2"]
