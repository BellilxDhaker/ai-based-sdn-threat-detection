"""Mitigation policy safety-guard tests (no SDN dependency)."""
from __future__ import annotations

from src.sdn.engine import FlowKey
from src.sdn.mitigation import MitigationPolicy

TCP_KEY = FlowKey(ip_proto=6, src_ip="10.0.0.3", src_port=40000,
                  dst_ip="10.0.0.2", dst_port=9000)


def _policy(**overrides) -> tuple[MitigationPolicy, dict]:
    clock = {"t": 1000.0}
    cfg = {
        "enabled": True, "test_mode": False, "min_confidence": 0.7,
        "max_blocks_per_minute": 30, "block_hard_timeout_sec": 30,
        "protected_hosts": [],
    }
    cfg.update(overrides)
    policy = MitigationPolicy(cfg, now_fn=lambda: clock["t"])
    return policy, clock


def test_disabled_policy_never_acts():
    policy, _ = _policy(enabled=False)
    assert policy.decide("f1", TCP_KEY, 0.99) == ("none", "mitigation_disabled")


def test_below_min_confidence():
    policy, _ = _policy(min_confidence=0.7)
    action, detail = policy.decide("f1", TCP_KEY, 0.69)
    assert action == "none" and "below_min_confidence" in detail
    assert policy.decide("f1", TCP_KEY, 0.70)[0] == "block"


def test_none_proba_skips_confidence_gate():
    policy, _ = _policy()
    assert policy.decide("f1", TCP_KEY, None)[0] == "block"


def test_protected_host_and_dhcp_and_multicast():
    policy, _ = _policy(protected_hosts=["10.0.0.2"])
    assert policy.decide("f1", TCP_KEY, 0.99) == ("none", "protected_host")
    dhcp = FlowKey(17, "10.0.0.3", 68, "255.255.255.255", 67)
    assert policy.decide("f2", dhcp, 0.99) == ("none", "dhcp_never_blocked")
    mcast = FlowKey(17, "10.0.0.3", 5000, "224.0.0.251", 5353)
    assert policy.decide("f3", mcast, 0.99) == ("none", "multicast_or_reserved")
    bad = FlowKey(17, "999.999.999.999", 1, "10.0.0.9", 2)
    assert policy.decide("f4", bad, 0.99) == ("none", "invalid_address")


def test_real_mode_blocks_once_per_window():
    policy, clock = _policy()
    assert policy.decide("f1", TCP_KEY, 0.95) == ("block", "classifier")
    assert policy.decide("f1", TCP_KEY, 0.95) == ("none", "already_blocked")
    clock["t"] += 31                       # block rule expired
    assert policy.decide("f1", TCP_KEY, 0.95)[0] == "block"


def test_test_mode_logs_once():
    policy, clock = _policy(test_mode=True)
    action, detail = policy.decide("f1", TCP_KEY, 0.95)
    assert action == "log_only" and "would block" in detail
    assert policy.decide("f1", TCP_KEY, 0.95) == ("none", "already_blocked")
    clock["t"] += 31                       # window expired -> may log again
    assert policy.decide("f1", TCP_KEY, 0.95)[0] == "log_only"


def test_rate_limit():
    policy, _ = _policy(max_blocks_per_minute=2)
    keys = [
        FlowKey(17, "10.0.0.3", 1000 + i, "10.0.0.2", 9000) for i in range(3)
    ]
    assert [policy.decide(f"f{i}", k, 0.9)[0] for i, k in enumerate(keys)] == \
        ["block", "block", "none"]
    assert policy.decide("f9", keys[2], 0.9) == ("none", "rate_limited")


def test_unblock_releases_flow():
    policy, _ = _policy()
    policy.decide("f1", TCP_KEY, 0.9)
    policy.unblock("f1")
    assert policy.decide("f1", TCP_KEY, 0.9)[0] == "block"


def test_make_action_and_unblock_counts():
    policy, _ = _policy()
    policy.decide("f1", TCP_KEY, 0.9)
    action = policy.make_action("f1", TCP_KEY, "test")
    assert action.hard_timeout == 30 and action.key is TCP_KEY
    assert policy.blocked_count == 1
