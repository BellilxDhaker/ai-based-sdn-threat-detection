"""Dataset acquisition with source fallbacks, integrity checks and manifest.

Sources (tried in order, see configs/data.yaml):
  1. Kaggle via kagglehub — anonymous, works in Google Colab without credentials.
     NOTE: the mirror's file names are swapped relative to their content;
     files are verified by row count / sha256, never by name.
  2. HuggingFace mirrors (CSV and parquet) — no authentication required.

Usage:
    python -m src.data.download
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import load_config, repo_root, resolve_path
from src.data.schema import validate_raw_schema

MANIFEST_NAME = "manifest.json"
CANONICAL = {"train": "unsw_nb15_train", "test": "unsw_nb15_test"}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_table(path: Path) -> pd.DataFrame:
    """Read a CSV or parquet partition file."""
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def pinned_sha256(partition: str) -> str | None:
    """Pinned integrity hash for an official CSV partition (configs/data.yaml)."""
    return load_config("data")["dataset"].get("sha256", {}).get(f"official_{partition}_csv")


def _expected(partition: str) -> dict[str, Any]:
    cfg = load_config("data")
    exp = cfg["dataset"]["expected"]
    return {
        "rows": exp[f"{partition}_rows"],
        "label_counts": exp["label_counts"][partition],
    }


def _store(src: Path, partition: str, raw_dir: Path, source: str, manifest: dict) -> Path:
    """Validate a fetched file and place it under its canonical name."""
    df = read_table(src)
    exp = _expected(partition)
    validate_raw_schema(
        df,
        partition=partition,
        expected_rows=exp["rows"],
        expected_label_counts=exp["label_counts"],
    )
    suffix = ".csv" if src.suffix == ".csv" else ".parquet"
    dest = raw_dir / f"{CANONICAL[partition]}{suffix}"
    if src.resolve() != dest.resolve():
        shutil.copyfile(src, dest)
    digest = sha256_of(dest)
    pinned = pinned_sha256(partition)
    # Parquet mirrors are different containers of the same rows, so only CSVs
    # are expected to match the pinned hash byte-for-byte.
    pin_matches = None if (pinned is None or suffix != ".csv") else (digest == pinned)
    if pin_matches is False:
        print(
            f"[download] WARNING {dest.name}: sha256 {digest[:16]}... does not match "
            f"pinned {pinned[:16]}... (row/label counts still verified)",
            file=sys.stderr,
        )
    try:
        stored_path: str = str(dest.relative_to(repo_root()))
    except ValueError:
        stored_path = str(dest)
    manifest["files"][partition] = {
        "path": stored_path,
        "source": source,
        "sha256": digest,
        "sha256_pinned": pinned,
        "sha256_verified": pin_matches,
        "rows": exp["rows"],
        "columns": int(df.shape[1]),
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    return dest


def _load_manifest(raw_dir: Path) -> dict:
    path = raw_dir / MANIFEST_NAME
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"files": {}}


def _save_manifest(raw_dir: Path, manifest: dict) -> None:
    (raw_dir / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )


def _existing_valid(raw_dir: Path, manifest: dict, partition: str) -> Path | None:
    info = manifest.get("files", {}).get(partition)
    if not info:
        return None
    path = repo_root() / info["path"]
    if not path.exists() or sha256_of(path) != info["sha256"]:
        return None
    try:
        validate_raw_schema(
            read_table(path),
            partition=partition,
            expected_rows=_expected(partition)["rows"],
            expected_label_counts=_expected(partition)["label_counts"],
        )
    except Exception as exc:
        print(f"[download] cached {path.name} failed validation ({exc}); refetching",
              file=sys.stderr)
        return None
    return path


def _fetch_kagglehub(ref: str, files: dict[str, str], raw_dir: Path, manifest: dict) -> dict[str, Path] | None:
    try:
        import kagglehub
    except ImportError:
        return None
    try:
        cache_dir = Path(kagglehub.dataset_download(ref))
    except Exception as exc:  # network, quota, package issues -> fall through
        print(f"[download] kagglehub failed ({exc}); trying URL mirrors", file=sys.stderr)
        return None
    out: dict[str, Path] = {}
    for partition, fname in files.items():
        src = cache_dir / fname
        if not src.exists():
            print(f"[download] mirror is missing {fname}", file=sys.stderr)
            return None
        out[partition] = _store(src, partition, raw_dir, f"kagglehub:{ref}", manifest)
    return out


def _adopt_existing(raw_dir: Path, manifest: dict, partition: str) -> Path | None:
    """Accept a manually placed canonical file (validates + registers it)."""
    for suffix in (".csv", ".parquet"):
        path = raw_dir / f"{CANONICAL[partition]}{suffix}"
        if not path.exists():
            continue
        try:
            exp = _expected(partition)
            validate_raw_schema(
                read_table(path),
                partition=partition,
                expected_rows=exp["rows"],
                expected_label_counts=exp["label_counts"],
            )
        except Exception as exc:
            print(f"[download] manual file {path.name} rejected: {exc}", file=sys.stderr)
            continue
        digest = sha256_of(path)
        pinned = pinned_sha256(partition)
        try:
            stored_path: str = str(path.relative_to(repo_root()))
        except ValueError:
            stored_path = str(path)
        manifest["files"][partition] = {
            "path": stored_path,
            "source": "manual",
            "sha256": digest,
            "sha256_pinned": pinned,
            "sha256_verified": None if (pinned is None or suffix != ".csv") else (digest == pinned),
            "rows": exp["rows"],
            "columns": int(read_table(path).shape[1]),
            "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        print(f"[download] adopted manually placed {path.name}", file=sys.stderr)
        return path
    return None


def _fetch_url(url: str, dest: Path, timeout_sec: int = 120) -> None:
    with urllib.request.urlopen(url, timeout=timeout_sec) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out)


def _fetch_urls(sources: list[dict], raw_dir: Path, manifest: dict) -> dict[str, Path] | None:
    out: dict[str, Path] = {}
    for src in sources:
        if src.get("type") != "url":
            continue
        for partition, key in (("train", "url_train"), ("test", "url_test")):
            if partition in out or key not in src:
                continue
            url = src[key]
            tmp = raw_dir / f"_download_{partition}{'.parquet' if url.endswith('parquet') else '.csv'}"
            try:
                _fetch_url(url, tmp)
                out[partition] = _store(tmp, partition, raw_dir, url, manifest)
                tmp.unlink(missing_ok=True)
            except Exception as exc:
                print(f"[download] {url} failed: {exc}", file=sys.stderr)
                tmp.unlink(missing_ok=True)
        if len(out) == 2:
            return out
    return out if len(out) == 2 else None


def download_dataset(raw_dir: Path | None = None, force: bool = False) -> dict[str, Path]:
    """Ensure both partitions exist locally; returns {'train': Path, 'test': Path}."""
    cfg = load_config("data")
    raw_dir = raw_dir or resolve_path(cfg["dataset"]["paths"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest(raw_dir)

    if not force:
        have = {p: _existing_valid(raw_dir, manifest, p) for p in CANONICAL}
        adopted = False
        for partition, path in have.items():
            if path is None:
                have[partition] = _adopt_existing(raw_dir, manifest, partition)
                adopted = adopted or have[partition] is not None
        if all(have.values()):
            if adopted:
                _save_manifest(raw_dir, manifest)
            print(f"[download] using cached files: {list(have)}")
            return have  # type: ignore[return-value]

    for src in cfg["dataset"]["sources"]:
        if src.get("type") == "kagglehub":
            result = _fetch_kagglehub(src["ref"], src["files"], raw_dir, manifest)
            if result:
                _save_manifest(raw_dir, manifest)
                print(f"[download] fetched via {src['ref']}: {list(result)}")
                return result

    result = _fetch_urls(cfg["dataset"]["sources"], raw_dir, manifest)
    if not result:
        raise RuntimeError(
            "All dataset sources failed. Download the official partitions manually from "
            f"{cfg['dataset']['official_page']} and place them in data/raw/ as "
            f"{CANONICAL['train']}.csv and {CANONICAL['test']}.csv "
            "(row counts and label counts are validated on the next run)."
        )
    _save_manifest(raw_dir, manifest)
    print(f"[download] fetched via URL mirrors: {list(result)}")
    return result


def main() -> None:
    paths = download_dataset()
    for partition, path in paths.items():
        df = read_table(path)
        print(f"{partition:5s} -> {path}  rows={len(df)}  cols={df.shape[1]}")


if __name__ == "__main__":
    main()
