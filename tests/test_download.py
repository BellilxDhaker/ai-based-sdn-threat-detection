"""Download helpers: pinned-hash lookup and table reading (no network)."""
from __future__ import annotations

import pandas as pd
import pytest

from src.data.download import pinned_sha256, read_table, sha256_of


def test_pinned_sha256_reads_config():
    for partition in ("train", "test"):
        digest = pinned_sha256(partition)
        assert isinstance(digest, str) and len(digest) == 64
        int(digest, 16)  # valid hex
    assert pinned_sha256("unknown_partition") is None


def test_read_table_csv_and_parquet(tmp_path):
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    csv_path = tmp_path / "t.csv"
    pq_path = tmp_path / "t.parquet"
    df.to_csv(csv_path, index=False)
    df.to_parquet(pq_path, index=False)
    pd.testing.assert_frame_equal(read_table(csv_path), df)
    pd.testing.assert_frame_equal(read_table(pq_path), df)


def test_sha256_of_stable(tmp_path):
    p = tmp_path / "blob.bin"
    p.write_bytes(b"hello")
    assert sha256_of(p) == (
        "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
    )
