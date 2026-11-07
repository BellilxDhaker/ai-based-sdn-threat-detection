"""Feature-construction tests: the single source of truth must hold everywhere."""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from src.config import resolve_path
from src.features import (
    FEATURE_ORDER,
    FlowPrimitives,
    build_feature_frame,
    build_feature_vector,
    encode_proto,
    feature_spec,
    primitives_from_dataset_row,
    primitives_from_openflow_stats,
    proto_from_ip_proto,
    validate_feature_frame,
    validate_feature_vector,
)


def test_feature_order_is_stable():
    assert FEATURE_ORDER == [
        "dur", "spkts", "dpkts", "sbytes", "dbytes",
        "sload", "dload", "rate", "smean", "dmean",
        "is_tcp", "is_udp",
    ]
    spec = feature_spec()
    assert spec["feature_order"] == FEATURE_ORDER
    assert spec["n_features"] == 12


def test_feature_spec_artifact_matches_code():
    path = resolve_path("models/feature_spec.json")
    if not path.exists():
        pytest.skip("models/feature_spec.json not trained yet")
    artifact = json.loads(path.read_text(encoding="utf-8"))
    assert artifact["feature_order"] == FEATURE_ORDER
    assert artifact["live_counter_alignment"]["l2_header_bytes_subtracted"] == 14


def test_derived_features_match_formulas():
    p = FlowPrimitives(dur=2.0, spkts=10, dpkts=5, sbytes=600.0, dbytes=300.0, proto="udp")
    vec = build_feature_vector(p)
    assert vec["sload"] == pytest.approx(600 * 8 / 2)
    assert vec["dload"] == pytest.approx(300 * 8 / 2)
    assert vec["rate"] == pytest.approx(15 / 2)
    assert vec["smean"] == pytest.approx(60.0)
    assert vec["dmean"] == pytest.approx(60.0)
    assert (vec["is_tcp"], vec["is_udp"]) == (0.0, 1.0)


def test_guards_zero_denominators():
    p = FlowPrimitives(dur=0.0, spkts=0, dpkts=3, sbytes=10.0, dbytes=90.0, proto="tcp")
    vec = build_feature_vector(p)
    assert vec["sload"] == 0.0 and vec["dload"] == 0.0 and vec["rate"] == 0.0
    assert vec["smean"] == 0.0
    assert vec["dmean"] == 30.0


def test_proto_encoding():
    assert encode_proto("tcp") == (1, 0)
    assert encode_proto("UDP") == (0, 1)
    assert encode_proto("icmp") == (0, 0)
    assert encode_proto(None) == (0, 0)
    assert proto_from_ip_proto(6) == "tcp"
    assert proto_from_ip_proto(17) == "udp"
    assert proto_from_ip_proto(1) == "other"
    assert proto_from_ip_proto(None) == "other"


def test_openflow_l2_subtraction():
    p = primitives_from_openflow_stats(
        duration_sec=2.0, fwd_pkts=10, bwd_pkts=5,
        fwd_bytes=10 * 74, bwd_bytes=5 * 74, ip_proto=17,
    )
    assert p.sbytes == 600.0 and p.dbytes == 300.0 and p.proto == "udp"


def test_openflow_never_negative():
    p = primitives_from_openflow_stats(
        duration_sec=-1.0, fwd_pkts=1, bwd_pkts=0,
        fwd_bytes=0, bwd_bytes=0, ip_proto=6, l2_header_bytes=14,
    )
    assert p.sbytes == 0.0 and p.dur == 0.0


def test_dataset_and_openflow_paths_agree():
    """A dataset row and equivalent OpenFlow counters yield identical features."""
    row = {"dur": 2.0, "spkts": 10, "dpkts": 5, "sbytes": 600.0, "dbytes": 300.0,
           "proto": "udp", "label": 1, "attack_cat": "DoS", "id": 7}
    frame = build_feature_frame(pd.DataFrame([row]))
    vec_live = build_feature_vector(primitives_from_openflow_stats(
        duration_sec=2.0, fwd_pkts=10, bwd_pkts=5,
        fwd_bytes=600 + 14 * 10, bwd_bytes=300 + 14 * 5, ip_proto=17,
    ))
    assert list(frame.columns) == FEATURE_ORDER
    for i, name in enumerate(FEATURE_ORDER):
        assert frame.iloc[0, i] == pytest.approx(vec_live[name]), name


def test_dataset_row_helper_matches_frame():
    row = {"dur": 1.5, "spkts": 4, "dpkts": 2, "sbytes": 200.0, "dbytes": 100.0,
           "proto": "Tcp", "extra": "ignored"}
    vec = build_feature_vector(primitives_from_dataset_row(row))
    frame = build_feature_frame(pd.DataFrame([row]))
    assert vec == dict(zip(FEATURE_ORDER, frame.iloc[0].tolist()))


def test_validate_feature_vector():
    good = build_feature_vector(FlowPrimitives(1.0, 2, 3, 100.0, 50.0, "tcp"))
    values = validate_feature_vector(good)
    assert isinstance(values, list) and len(values) == 12
    with pytest.raises(ValueError, match="missing keys"):
        validate_feature_vector({k: v for k, v in good.items() if k != "rate"})
    bad = dict(good)
    bad["sload"] = math.nan
    with pytest.raises(ValueError, match="Non-finite"):
        validate_feature_vector(bad)


def test_validate_feature_frame_reorders_and_rejects():
    good = build_feature_vector(FlowPrimitives(1.0, 2, 3, 100.0, 50.0, "udp"))
    df = pd.DataFrame([good])[list(reversed(FEATURE_ORDER))]
    out = validate_feature_frame(df)
    assert list(out.columns) == FEATURE_ORDER
    with pytest.raises(ValueError, match="missing columns"):
        validate_feature_frame(pd.DataFrame([{"dur": 1.0}]))
    bad = pd.DataFrame([good])
    bad.loc[0, "rate"] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        validate_feature_frame(bad)
