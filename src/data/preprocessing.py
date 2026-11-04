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


def _with_row_ids(df: pd.DataFrame, partition: str) -> pd.DataFrame:
    out = df.copy()
    if "id" in out.columns:
        out.insert(0, "row_id", [f"{partition}:{int(i)}" for i in out["id"]])
    else:
        out.insert(0, "row_id", [f"{partition}:{i + 1}" for i in range(len(out))])
    return out


def _summary(df: pd.DataFrame) -> dict[str, Any]:
    counts = {int(k): int(v) for k, v in df[LABEL_COLUMN].astype(int).value_counts().items()}
    return {
        "rows": int(len(df)),
        "label_counts": counts,
        "attack_ratio": round(counts.get(1, 0) / max(len(df), 1), 4),
    }


def build_processed(force_download: bool = False) -> dict[str, Any]:
    """Run the full data pipeline; writes data/processed/* and returns the report."""
    cfg = load_config("data")
    raw_paths = download_dataset(force=force_download)
    raw_dir = resolve_path(cfg["dataset"]["paths"]["raw_dir"])
    processed_dir = resolve_path(cfg["dataset"]["paths"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    expected = cfg["dataset"]["expected"]

    raw: dict[str, pd.DataFrame] = {}
    schema_summaries = {}
    for partition in ("train", "test"):
        df = read_table(raw_paths[partition])
        schema_summaries[partition] = validate_raw_schema(
            df,
            partition=partition,
            expected_rows=expected[f"{partition}_rows"],
            expected_label_counts=expected["label_counts"][partition],
        )
        raw[partition] = df

    train, train_stats = clean_partition(raw["train"], "train", cfg)
    test, test_stats = clean_partition(raw["test"], "test", cfg)
    train, test, leakage_test = drop_cross_split_leakage(train, test, cfg)

    train_df, val_df = train_test_split(
        train,
        test_size=cfg["preprocessing"]["val_fraction"],
        random_state=cfg["preprocessing"]["seed"],
        stratify=train[LABEL_COLUMN],
    )
    # The validation split must also be free of model-space train overlap,
    # otherwise the threshold/FPR estimates are optimistic.
    train_df, val_df, leakage_val = drop_cross_split_leakage(
        train_df.reset_index(drop=True), val_df.reset_index(drop=True), cfg
    )
    train_df = _with_row_ids(train_df, "train")
    val_df = _with_row_ids(val_df, "val")
    test_df = _with_row_ids(test.reset_index(drop=True), "test")

    for name, df in (("train", train_df), ("val", val_df), ("test", test_df)):
        df.to_parquet(processed_dir / SPLIT_FILES[name], index=False)

    assignments = pd.concat(
        [
            pd.DataFrame({"row_id": df["row_id"], "split": name})
            for name, df in (("train", train_df), ("val", val_df), ("test", test_df))
        ],
        ignore_index=True,
    )
    assignments.to_csv(processed_dir / "split_assignments.csv", index=False)

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": cfg["dataset"]["name"],
        "sources": {p: str(raw_paths[p].name) for p in raw_paths},
        "schema": schema_summaries,
        "cleaning": {"train": train_stats, "test": test_stats},
        "signature_space": {
            "columns": list(FEATURE_ORDER),
            "note": (
                "conflict/duplicate/leakage signatures are hashes of the 12 model "
                "features (src/features.py) — the space the classifier sees"
            ),
        },
        "cross_split_leakage_rows_removed_from_test": leakage_test,
        "cross_split_leakage_rows_removed_from_val": leakage_val,
        "seed": cfg["preprocessing"]["seed"],
        "val_fraction": cfg["preprocessing"]["val_fraction"],
        "splits": {
            "train": _summary(train_df),
            "val": _summary(val_df),
            "test": _summary(test_df),
        },
        "files": {**SPLIT_FILES, "split_assignments": "split_assignments.csv"},
    }
    (processed_dir / "preprocessing_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    return report


def load_processed(processed_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    """Load train/val/test produced by build_processed()."""
    cfg = load_config("data")
    processed_dir = processed_dir or resolve_path(cfg["dataset"]["paths"]["processed_dir"])
    out = {}
    for name, fname in SPLIT_FILES.items():
        path = processed_dir / fname
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found — run `python -m src.data.preprocessing` first"
            )
        out[name] = pd.read_parquet(path)
    return out


def main() -> None:
    report = build_processed()
    print(json.dumps(report["splits"], indent=2))
    print(f"cleaning: {json.dumps(report['cleaning'])}")
    print(
        "cross-split leakage removed — test: "
        f"{report['cross_split_leakage_rows_removed_from_test']}, "
        f"val: {report['cross_split_leakage_rows_removed_from_val']}"
    )
    print(f"processed -> {resolve_path(load_config('data')['dataset']['paths']['processed_dir'])}")


if __name__ == "__main__":
    main()
