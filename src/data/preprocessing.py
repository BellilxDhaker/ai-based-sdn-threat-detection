"""Cleaning, leakage control, reproducible splitting and processed artefacts.

Pipeline (order matters and is recorded in preprocessing_report.json):
  1. schema validation of both official partitions
  2. dtype coercion, missing / infinite value handling
  3. label-conflict removal in MODEL SPACE (identical 12-feature vectors with
     contradictory labels are unlearnable and are removed entirely)
  4. within-split duplicate removal in MODEL SPACE (memorisation guard)
  5. cross-split signature removal train -> validation and train -> test in
     MODEL SPACE (leakage guard measured in the space the classifier sees)
  6. stratified train/validation split carved from the official training partition
  7. persist train/val/test + split_assignments.csv + preprocessing_report.json

Why model space? The classifier only ever sees the 12 derived features
(src/features.py). Two rows that differ in raw columns (sttl, ct_*, ...) but are
identical in those 12 features are duplicates *from the model's point of view*;
hashing the 44 raw columns misses them and inflates every reported metric.

Usage:
    python -m src.data.preprocessing
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import load_config, resolve_path
from src.data.download import download_dataset, read_table
from src.data.schema import CATEGORY_COLUMN, LABEL_COLUMN, validate_raw_schema
from src.features import FEATURE_ORDER, build_feature_frame

CATEGORICAL_COLUMNS = {"proto", "service", "state", CATEGORY_COLUMN}
SPLIT_FILES = {"train": "train.parquet", "val": "val.parquet", "test": "test.parquet"}


def model_space_signature(df: pd.DataFrame) -> pd.Series:
    """Hash each row's 12-feature model-space representation.

    Rows with identical model inputs get identical hashes regardless of the
    raw columns they came from — this is the space the classifier sees.
    """
    X = build_feature_frame(df)
    return pd.util.hash_pandas_object(X, index=False)


def clean_partition(
    df: pd.DataFrame, partition: str, cfg: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Dtype coercion + missing/inf handling + label conflicts + duplicate removal.

    Conflicts and duplicates are resolved in MODEL SPACE (the 12 derived
    features), so rows that are identical to the classifier are collapsed even
    when their unused raw columns differ.
    """
    pre = cfg["preprocessing"]
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    stats: dict[str, int] = {}

    numeric_cols = [c for c in df.columns if c not in CATEGORICAL_COLUMNS]
    before = len(df)
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    inf_mask = np.isinf(
        df[numeric_cols].to_numpy(dtype=np.float64, na_value=np.nan)
    ).any(axis=1)
    stats["dropped_non_finite_rows"] = int(inf_mask.sum())
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)

    # Every row must be usable for features (numeric primitives + proto) and for
    # per-category reporting (attack_cat); service/state may legitimately be NaN.
    required = numeric_cols + ["proto", CATEGORY_COLUMN]
    na_mask = df[required].isna().any(axis=1).to_numpy()
    stats["dropped_missing_rows"] = int((na_mask & ~inf_mask).sum())
    df = df[~na_mask].copy()

    # Identical model inputs with contradictory labels are ambiguous -> remove all.
    sig = model_space_signature(df)
    conflict_labels = df.assign(_sig=sig).groupby("_sig")[LABEL_COLUMN].nunique()
    bad_sigs = set(conflict_labels[conflict_labels > 1].index)
    if bad_sigs:
        mask = sig.isin(bad_sigs)
        stats["dropped_label_conflict_rows"] = int(mask.sum())
        df, sig = df[~mask].copy(), sig[~mask]

    if pre["drop_within_split_duplicates"]:
        dup_mask = sig.duplicated(keep="first")
        stats["dropped_within_split_duplicates"] = int(dup_mask.sum())
        df, sig = df[~dup_mask].copy(), sig[~dup_mask]
    else:
        stats["dropped_within_split_duplicates"] = 0

    stats["dropped_rows_total_cleaning"] = before - len(df)
    df = df.reset_index(drop=True)
    return df, stats


def drop_cross_split_leakage(
    train: pd.DataFrame, test: pd.DataFrame, cfg: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Remove test rows whose MODEL-SPACE signature already occurs in train."""
    train_sig = set(model_space_signature(train))
    test_sig = model_space_signature(test)
    leak = test_sig.isin(train_sig)
    n = int(leak.sum())
    if cfg["preprocessing"]["drop_cross_split_leakage"]:
        test = test[~leak].copy().reset_index(drop=True)
    return train, test, n
