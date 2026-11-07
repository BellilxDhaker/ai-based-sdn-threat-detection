"""FlowEngine tests: counters, windows, batching, decisions, event log."""
from __future__ import annotations

import pytest

from src.features import FEATURE_ORDER
from src.sdn.engine import FlowEngine, FlowKey, FlowStatsUpdate
from src.sdn.mitigation import MitigationPolicy

KEY = FlowKey(ip_proto=17, src_ip="10.0.0.3", src_port=40000,
              dst_ip="10.0.0.2", dst_port=9000)
NORMAL_KEY = FlowKey(ip_proto=1, src_ip="10.0.0.1", src_port=0,
                     dst_ip="10.0.0.2", dst_port=0)


class RuleBasedDetector:
    """Deterministic fake: attack iff the rate feature exceeds 100 pps."""

    name = "rule-based"

    def __init__(self):
        self.batches: list[int] = []
        self.fail = False

    def classify(self, rows):
        self.batches.append(len(rows))
        if self.fail:
            raise RuntimeError("boom")
        out = []
        for row in rows:
            attack = row[FEATURE_ORDER.index("rate")] > 100
            out.append((int(attack), 0.99 if attack else 0.01, 0.05))
        return out


def _engine(detector=None, clock=None, policy_cfg=None, **kw):
    clock = clock if clock is not None else {"t": 0.0}
    events: list[dict] = []
    policy = MitigationPolicy(
        {**{"enabled": True, "test_mode": False, "min_confidence": 0.7,
            "max_blocks_per_minute": 100, "block_hard_timeout_sec": 30},
         **(policy_cfg or {})},
        now_fn=lambda: clock["t"],
    )
    engine = FlowEngine(
        detector=detector or RuleBasedDetector(),
        policy=policy,
        min_packets=8,
        min_observable_sec=1.0,
        idle_finalize_sec=2.0,
        max_window_sec=10.0,
        now_fn=lambda: clock["t"],
        emit=events.append,
        **kw,
    )
    return engine, clock, events


def _observe(engine, key, fwd_pkts, fwd_bytes, bwd_pkts=0, bwd_bytes=0):
    engine.observe([FlowStatsUpdate(key, fwd_pkts, fwd_bytes, bwd_pkts, bwd_bytes)])


def test_accumulates_counters_and_deltas():
    engine, clock, _ = _engine()
    _observe(engine, KEY, 10, 740)
    _observe(engine, KEY, 15, 1110, 2, 148)
    st = engine.flows[KEY.flow_id]
    assert (st.fwd_pkts, st.fwd_bytes, st.bwd_pkts, st.bwd_bytes) == (15, 1110, 2, 148)
    assert engine.counters["flows_seen"] == 1


def test_counter_reset_reinterpreted_as_fresh_totals():
    engine, _, _ = _engine()
    _observe(engine, KEY, 100, 7400)
    _observe(engine, KEY, 30, 2220)          # switch re-installed the rule
    st = engine.flows[KEY.flow_id]
    assert st.fwd_pkts == 130 and st.fwd_bytes == 9620


def test_no_classification_below_min_packets_or_age():
    engine, clock, _ = _engine()
    _observe(engine, KEY, 4, 296)
    clock["t"] = 0.5                       # younger than min_observable_sec
    assert engine.tick() == [] and engine.counters["classified"] == 0
    _observe(engine, KEY, 8, 592)          # still below min_packets
    clock["t"] = 0.6
    assert engine.tick() == [] and engine.counters["classified"] == 0
    _observe(engine, KEY, 12, 888)
    clock["t"] = 1.5                       # now eligible, rate is low -> normal
    assert engine.tick() == [] and engine.counters["classified"] == 1
    _observe(engine, KEY, 4000, 296000)    # burst -> high rate
    clock["t"] = 2.5
    decisions = engine.tick()
    assert len(decisions) == 1 and decisions[0].action == "block"
    assert engine.counters["blocked"] == 1
    assert engine.flows[KEY.flow_id].final is True


def test_blocked_flow_not_reclassified():
    engine, clock, _ = _engine()
    _observe(engine, KEY, 4000, 296000)
    clock["t"] = 1.0
    _observe(engine, KEY, 4000, 296000)    # refresh counters/duration
    clock["t"] = 2.0
    engine.tick()
    n = engine.counters["classified"]
    clock["t"] = 3.0
    _observe(engine, KEY, 5000, 370000)
    engine.tick()
    assert engine.counters["classified"] == n


def test_normal_flow_batched_once_and_finalised_on_idle():
    engine, clock, events = _engine()
    _observe(engine, NORMAL_KEY, 50, 3700, 50, 3700)
    clock["t"] = 2.0
    _observe(engine, NORMAL_KEY, 55, 4070, 55, 4070)   # traffic continues
    engine.tick()                          # classified normal (rate~55)
    assert engine.counters["classified"] == 1
    clock["t"] = 2.5
    _observe(engine, NORMAL_KEY, 60, 4440, 60, 4440)
    clock["t"] = 3.0
    engine.tick()                          # still active -> re-classified
    assert engine.counters["classified"] == 2
    clock["t"] = 6.0                       # 3 s of silence -> idle finalise
    engine.tick()
    finals = [e for e in events if e["type"] == "final"]
    assert len(finals) == 1
    assert finals[0]["reason"] == "idle"
    assert finals[0]["classification"]["label"] == 0
    assert engine.flows[NORMAL_KEY.flow_id].final is True


def test_max_window_finalises_long_flows():
    engine, clock, events = _engine()
    _observe(engine, NORMAL_KEY, 5, 370)
    clock["t"] = 11.0                      # older than max_window_sec
    engine.tick()
    finals = [e for e in events if e["type"] == "final"]
    assert finals and finals[0]["reason"] == "max_window"
    assert finals[0]["classification"] is None     # never eligible for scoring


def test_micro_batch_across_flows():
    detector = RuleBasedDetector()
    engine, clock, _ = _engine(detector=detector)
    keys = [FlowKey(17, "10.0.0.3", 5000 + i, "10.0.0.2", 9000) for i in range(3)]
    for k in keys:
        _observe(engine, k, 10, 740)
    clock["t"] = 2.0
    engine.tick()
    assert detector.batches == [3]         # one batched call, not three


def test_features_for_matches_live_alignment():
    engine, _, _ = _engine()
    _observe(engine, KEY, 10, 740, 5, 370)
    engine.flows[KEY.flow_id].last_seen = 2.0
    vec = engine.features_for(engine.flows[KEY.flow_id])
    assert vec["dur"] == 2.0
    assert vec["sbytes"] == 600.0 and vec["dbytes"] == 300.0   # 14 B/packet removed
    assert vec["rate"] == pytest.approx(15 / 2)
    assert vec["is_udp"] == 1.0


def test_classifier_failure_is_swallowed():
    detector = RuleBasedDetector()
    detector.fail = True
    engine, clock, events = _engine(detector=detector)
    _observe(engine, KEY, 4000, 296000)
    clock["t"] = 2.0
    assert engine.tick() == []             # no crash, no decisions
    errors = [e for e in events if e["type"] == "error"]
    assert errors and "classifier failure" in errors[0]["detail"]
    assert engine.counters["errors"] == 1


def test_eviction_bounds_memory():
    engine, clock, events = _engine(max_tracked_flows=2)
    k1 = FlowKey(17, "10.0.0.3", 1, "10.0.0.2", 9000)
    k2 = FlowKey(17, "10.0.0.3", 2, "10.0.0.2", 9000)
    k3 = FlowKey(17, "10.0.0.3", 3, "10.0.0.2", 9000)
    _observe(engine, k1, 5, 370)
    clock["t"] = 1.0
    _observe(engine, k2, 5, 370)
    clock["t"] = 2.0
    _observe(engine, k3, 5, 370)
    assert engine.counters["evicted"] == 1
    assert len(engine.flows) == 2
    assert any(e["type"] == "evicted" for e in events)


def test_test_mode_log_only_keeps_flow_open():
    engine, clock, events = _engine(policy_cfg={"test_mode": True})
    _observe(engine, KEY, 4000, 296000)
    clock["t"] = 1.0
    _observe(engine, KEY, 5000, 370000)    # counters must grow to extend the flow
    clock["t"] = 2.0
    decisions = engine.tick()
    assert decisions[0].action == "log_only"
    assert engine.counters["log_only"] == 1 and engine.counters["blocked"] == 0
    assert engine.flows[KEY.flow_id].final is False
    clock["t"] = 3.0
    _observe(engine, KEY, 6000, 444000)
    engine.tick()                          # deduped: no second action
    assert engine.counters["log_only"] == 1


def test_summary_counts():
    engine, clock, _ = _engine()
    _observe(engine, KEY, 4000, 296000)
    _observe(engine, NORMAL_KEY, 20, 1480)
    clock["t"] = 1.0
    _observe(engine, KEY, 5000, 370000)
    _observe(engine, NORMAL_KEY, 25, 1850)
    clock["t"] = 2.0
    engine.tick()
    s = engine.summary()
    assert s["flows_seen"] == 2
    assert s["attack_flows"] == 1
    assert s["blocked"] == 1
