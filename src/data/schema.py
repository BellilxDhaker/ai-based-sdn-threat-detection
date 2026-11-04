"""UNSW-NB15 schema contract: expected columns, labels and integrity checks.

Column list captured from the official partition files (45 columns) during
dataset screening; any deviation fails fast with an explicit message instead of
producing silently wrong features.
"""
from __future__ import annotations

from typing import Any, Mapping

import pandas as pd

EXPECTED_COLUMNS: list[str] = [
    "id", "dur", "proto", "service", "state", "spkts", "dpkts", "sbytes", "dbytes",
    "rate", "sttl", "dttl", "sload", "dload", "sloss", "dloss", "sinpkt", "dinpkt",
    "sjit", "djit", "swin", "stcpb", "dtcpb", "dwin", "tcprtt", "synack", "ackdat",
    "smean", "dmean", "trans_depth", "response_body_len", "ct_srv_src", "ct_state_ttl",
    "ct_dst_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm",
    "is_ftp_login", "ct_ftp_cmd", "ct_flw_http_mthd", "ct_src_ltm", "ct_srv_dst",
    "is_sm_ips_ports", "attack_cat", "label",
]

# `id` is absent from the HuggingFace parquet mirror; everything else is required.
REQUIRED_COLUMNS: list[str] = [c for c in EXPECTED_COLUMNS if c != "id"]

LABEL_COLUMN = "label"
CATEGORY_COLUMN = "attack_cat"
VALID_LABELS = {0, 1}


class SchemaError(ValueError):
    """Raised when a dataset file violates the expected schema."""


def validate_raw_schema(
    df: pd.DataFrame,
    *,
    partition: str,
    expected_rows: int | None = None,
    expected_label_counts: Mapping[int, int] | None = None,
) -> dict[str, Any]:
    """Validate one raw partition; returns a summary dict or raises SchemaError."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"{partition}: missing required columns {missing}")

    n_rows = len(df)
    if expected_rows is not None and n_rows != expected_rows:
        raise SchemaError(
            f"{partition}: expected {expected_rows} rows, got {n_rows} "
            "(wrong file or corrupted download)"
        )

    numeric_labels = pd.to_numeric(df[LABEL_COLUMN], errors="coerce")
    if numeric_labels.isna().any():
        raise SchemaError(
            f"{partition}: {LABEL_COLUMN} contains {int(numeric_labels.isna().sum())} "
            "missing or non-numeric values"
        )
    labels = set(numeric_labels.unique())
    if not labels <= VALID_LABELS:
        raise SchemaError(f"{partition}: label column contains {sorted(labels)}, expected {{0, 1}}")

    label_counts = {
        int(k): int(v) for k, v in df[LABEL_COLUMN].astype(int).value_counts().items()
    }
    if expected_label_counts is not None:
        expected = {int(k): int(v) for k, v in expected_label_counts.items()}
        if label_counts != expected:
            raise SchemaError(
                f"{partition}: label counts {label_counts} != expected {expected}"
            )

    if df[CATEGORY_COLUMN].isna().any():
        raise SchemaError(f"{partition}: {CATEGORY_COLUMN} contains missing values")

    return {
        "partition": partition,
        "rows": n_rows,
        "columns": len(df.columns),
        "label_counts": label_counts,
        "has_id": "id" in df.columns,
        "category_counts": {
            str(k): int(v) for k, v in df[CATEGORY_COLUMN].value_counts().items()
        },
    }
