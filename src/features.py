"""Single source of truth for the feature representation.

The same functions produce the training matrix (from dataset rows) and the
inference vector (from live OpenFlow flow statistics). Any change here changes
BOTH sides simultaneously, which is the project's central safeguard against
train/serve skew.

Feature order (12):
    dur, spkts, dpkts, sbytes, dbytes, sload, dload, rate, smean, dmean, is_tcp, is_udp
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

FEATURE_ORDER: list[str] = [
    "dur", "spkts", "dpkts", "sbytes", "dbytes",
    "sload", "dload", "rate", "smean", "dmean",
    "is_tcp", "is_udp",
]

DATASET_PRIMITIVE_COLUMNS: list[str] = ["dur", "spkts", "dpkts", "sbytes", "dbytes", "proto"]

L2_HEADER_BYTES_DEFAULT = 14
IP_PROTO_TCP = 6
IP_PROTO_UDP = 17
PROTO_TO_IP_PROTO = {"tcp": IP_PROTO_TCP, "udp": IP_PROTO_UDP}
IP_PROTO_TO_PROTO = {v: k for k, v in PROTO_TO_IP_PROTO.items()}

FORMULAS: dict[str, str] = {
    "dur": "flow duration in seconds (first -> last packet)",
    "spkts": "packets, source -> destination",
    "dpkts": "packets, destination -> source",
    "sbytes": "bytes, source -> destination (IP level)",
    "dbytes": "bytes, destination -> source (IP level)",
    "sload": "sbytes * 8 / dur  (bit/s); 0 when dur == 0",
    "dload": "dbytes * 8 / dur  (bit/s); 0 when dur == 0",
    "rate": "(spkts + dpkts) / dur  (packet/s); 0 when dur == 0",
    "smean": "sbytes / spkts  (bytes/packet); 0 when spkts == 0",
    "dmean": "dbytes / dpkts  (bytes/packet); 0 when dpkts == 0",
    "is_tcp": "1 if proto == tcp else 0",
    "is_udp": "1 if proto == udp else 0",
}

GUARDS: dict[str, str] = {
    "dur == 0": "sload = dload = rate = 0",
    "spkts == 0": "smean = 0",
    "dpkts == 0": "dmean = 0",
    "non-finite input": "invalid, rejected by validate_feature_vector",
}


# --------------------------------------------------------------------------- #
# Derived quantities (vectorised: accept scalars, arrays, Series)
# --------------------------------------------------------------------------- #
def _derive_per_second(numerator: Any, dur: Any) -> np.ndarray:
    """numerator / dur in per-second units; 0 when dur <= 0."""
    dur_a = np.asarray(dur, dtype=np.float64)
    safe = np.where(dur_a > 0, dur_a, 1.0)
    return np.where(dur_a > 0, np.asarray(numerator, dtype=np.float64) / safe, 0.0)


def derive_sload(dur: Any, sbytes: Any) -> np.ndarray:
    return _derive_per_second(np.asarray(sbytes, dtype=np.float64) * 8.0, dur)


def derive_dload(dur: Any, dbytes: Any) -> np.ndarray:
    return _derive_per_second(np.asarray(dbytes, dtype=np.float64) * 8.0, dur)


def derive_rate(dur: Any, spkts: Any, dpkts: Any) -> np.ndarray:
    pkts = np.asarray(spkts, dtype=np.float64) + np.asarray(dpkts, dtype=np.float64)
    return _derive_per_second(pkts, dur)


def derive_smean(sbytes: Any, spkts: Any) -> np.ndarray:
    spkts_a = np.asarray(spkts, dtype=np.float64)
    safe = np.where(spkts_a > 0, spkts_a, 1.0)
    return np.where(spkts_a > 0, np.asarray(sbytes, dtype=np.float64) / safe, 0.0)


def derive_dmean(dbytes: Any, dpkts: Any) -> np.ndarray:
    dpkts_a = np.asarray(dpkts, dtype=np.float64)
    safe = np.where(dpkts_a > 0, dpkts_a, 1.0)
    return np.where(dpkts_a > 0, np.asarray(dbytes, dtype=np.float64) / safe, 0.0)


def encode_proto(proto: str | None) -> tuple[int, int]:
    """(is_tcp, is_udp); everything else (including ICMP/ARP/unknown) -> (0, 0)."""
    p = (proto or "").strip().lower()
    return int(p == "tcp"), int(p == "udp")


def proto_from_ip_proto(ip_proto: int | None) -> str:
    if ip_proto is None:
        return "other"
    return IP_PROTO_TO_PROTO.get(int(ip_proto), "other")


# --------------------------------------------------------------------------- #
# Primitives
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class FlowPrimitives:
    """The six raw quantities from which every feature is derived."""

    dur: float
    spkts: int
    dpkts: int
    sbytes: float
    dbytes: float
    proto: str


def primitives_from_dataset_row(row: Mapping[str, Any]) -> FlowPrimitives:
    """Dataset side: raw UNSW-NB15 columns -> primitives."""
    missing = [c for c in DATASET_PRIMITIVE_COLUMNS if c not in row]
    if missing:
        raise KeyError(f"Dataset row is missing primitive columns: {missing}")
    return FlowPrimitives(
        dur=float(row["dur"]),
        spkts=int(row["spkts"]),
        dpkts=int(row["dpkts"]),
        sbytes=float(row["sbytes"]),
        dbytes=float(row["dbytes"]),
        proto=str(row["proto"]).strip().lower(),
    )


def primitives_from_openflow_stats(
    *,
    duration_sec: float,
    fwd_pkts: int,
    bwd_pkts: int,
    fwd_bytes: int,
    bwd_bytes: int,
    ip_proto: int | None,
    l2_header_bytes: int = L2_HEADER_BYTES_DEFAULT,
) -> FlowPrimitives:
    """Live side: bidirectional OpenFlow flow statistics -> primitives.

    Open vSwitch byte counters include the Ethernet header; the dataset records
    IP-level bytes (observed minimum sbytes = 28 = IPv4 + ICMP headers), so
    ``l2_header_bytes`` are subtracted per packet. Pass 0 to disable.
    """
    fwd = max(int(fwd_pkts), 0)
    bwd = max(int(bwd_pkts), 0)
    fwd_b = max(float(fwd_bytes) - l2_header_bytes * fwd, 0.0)
    bwd_b = max(float(bwd_bytes) - l2_header_bytes * bwd, 0.0)
    return FlowPrimitives(
        dur=max(float(duration_sec), 0.0),
        spkts=fwd,
        dpkts=bwd,
        sbytes=fwd_b,
        dbytes=bwd_b,
        proto=proto_from_ip_proto(ip_proto),
    )


# --------------------------------------------------------------------------- #
# Feature construction
# --------------------------------------------------------------------------- #
def build_feature_vector(p: FlowPrimitives) -> dict[str, float]:
    """Primitives -> ordered feature mapping (live inference path)."""
    is_tcp, is_udp = encode_proto(p.proto)
    return {
        "dur": float(p.dur),
        "spkts": float(p.spkts),
        "dpkts": float(p.dpkts),
        "sbytes": float(p.sbytes),
        "dbytes": float(p.dbytes),
        "sload": float(derive_sload(p.dur, p.sbytes)),
        "dload": float(derive_dload(p.dur, p.dbytes)),
        "rate": float(derive_rate(p.dur, p.spkts, p.dpkts)),
        "smean": float(derive_smean(p.sbytes, p.spkts)),
        "dmean": float(derive_dmean(p.dbytes, p.dpkts)),
        "is_tcp": float(is_tcp),
        "is_udp": float(is_udp),
    }


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Dataset side: primitive columns -> model input matrix (exact FEATURE_ORDER)."""
    missing = [c for c in DATASET_PRIMITIVE_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"DataFrame is missing primitive columns: {missing}")
    out = pd.DataFrame(index=df.index)
    out["dur"] = df["dur"].astype(np.float64)
    out["spkts"] = df["spkts"].astype(np.float64)
    out["dpkts"] = df["dpkts"].astype(np.float64)
    out["sbytes"] = df["sbytes"].astype(np.float64)
    out["dbytes"] = df["dbytes"].astype(np.float64)
    out["sload"] = derive_sload(out["dur"], out["sbytes"])
    out["dload"] = derive_dload(out["dur"], out["dbytes"])
    out["rate"] = derive_rate(out["dur"], out["spkts"], out["dpkts"])
    out["smean"] = derive_smean(out["sbytes"], out["spkts"])
    out["dmean"] = derive_dmean(out["dbytes"], out["dpkts"])
    proto = df["proto"].astype(str).str.strip().str.lower()
    out["is_tcp"] = (proto == "tcp").astype(np.float64)
    out["is_udp"] = (proto == "udp").astype(np.float64)
    return out[FEATURE_ORDER].astype(np.float64)


def validate_feature_vector(vec: Mapping[str, float]) -> list[float]:
    """Validate a live feature vector; returns FEATURE_ORDER values or raises."""
    missing = [f for f in FEATURE_ORDER if f not in vec]
    if missing:
        raise ValueError(f"Feature vector is missing keys: {missing}")
    values = [float(vec[f]) for f in FEATURE_ORDER]
    if not all(np.isfinite(v) for v in values):
        bad = [f for f, v in zip(FEATURE_ORDER, values) if not np.isfinite(v)]
        raise ValueError(f"Non-finite feature values: {bad}")
    return values


def validate_feature_frame(X: pd.DataFrame) -> pd.DataFrame:
    """Enforce column order/dtype for batch inference; raises on drift."""
    missing = [f for f in FEATURE_ORDER if f not in X.columns]
    if missing:
        raise ValueError(f"Feature matrix is missing columns: {missing}")
    out = X[FEATURE_ORDER].astype(np.float64)
    if not np.isfinite(out.to_numpy()).all():
        raise ValueError("Feature matrix contains non-finite values")
    return out


# --------------------------------------------------------------------------- #
# Specification artifact
# --------------------------------------------------------------------------- #
def feature_spec(dataset_info: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """JSON-serialisable feature contract saved next to the model."""
    return {
        "version": "1.0",
        "feature_order": list(FEATURE_ORDER),
        "n_features": len(FEATURE_ORDER),
        "formulas": dict(FORMULAS),
        "guards": dict(GUARDS),
        "protocol_encoding": {
            "tcp": {"is_tcp": 1, "is_udp": 0},
            "udp": {"is_tcp": 0, "is_udp": 1},
            "other/icmp/arp": {"is_tcp": 0, "is_udp": 0},
        },
        "dataset_source_columns": list(DATASET_PRIMITIVE_COLUMNS),
        "openflow_source_counters": [
            "duration_sec", "fwd_pkts", "bwd_pkts", "fwd_bytes", "bwd_bytes", "ip_proto",
        ],
        "live_counter_alignment": {
            "l2_header_bytes_subtracted": L2_HEADER_BYTES_DEFAULT,
            "reason": "OVS counts Ethernet frames, dataset records IP-level bytes",
        },
        "dataset": dict(dataset_info or {}),
    }
