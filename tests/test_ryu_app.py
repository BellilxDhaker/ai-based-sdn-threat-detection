"""Ryu application tests using the in-process fake Ryu (no OVS/root needed)."""
from __future__ import annotations

import copy
import importlib
import json
import struct
import sys
from types import SimpleNamespace

import pytest

from src.config import load_config as real_load_config

pytestmark = pytest.mark.usefixtures("fake_ryu")


def _load_app(fake_ryu, monkeypatch, tmp_path, *, test_mode: bool = True):
    thr_path = tmp_path / "threshold.json"
    thr_path.write_text(json.dumps(
        {"pps_threshold": 100.0, "bps_threshold": 1e12, "method": "fixed"}
    ), encoding="utf-8")
    cfg = copy.deepcopy(real_load_config("sdn"))
    cfg["detector"]["source"] = "threshold"
    cfg["detector"]["threshold_path"] = str(thr_path)
    cfg["detector"]["min_confidence"] = 0.5
    cfg["mitigation"]["test_mode"] = test_mode
    cfg["logging"]["file"] = str(tmp_path / "events.jsonl")

    sys.modules.pop("src.sdn.ryu_app", None)
    import src.sdn.ryu_app as ryu_app
    ryu_app = importlib.reload(ryu_app)
    monkeypatch.setattr(ryu_app, "load_config", lambda name: cfg)
    monkeypatch.setenv("SDN_TEST_MODE", "1" if test_mode else "0")
    monkeypatch.delenv("SDN_DETECTOR", raising=False)
    monkeypatch.delenv("SDN_MITIGATION", raising=False)
    monkeypatch.setenv("SDN_EVENT_LOG", str(tmp_path / "events.jsonl"))

    app = ryu_app.SDNAnomalyApp()
    clock = {"t": 1000.0}
    app.engine._now = lambda: clock["t"]
    app.policy._now = lambda: clock["t"]
    return app, clock, tmp_path / "events.jsonl"


def _connected(app, fake_ryu, dpid: int = 1):
    dp = fake_ryu.FakeDatapath(dpid)
    app.switch_features_handler(fake_ryu.EventOFPSwitchFeatures(
        SimpleNamespace(datapath=dp)))
    return dp


def _packet_in(app, fake_ryu, dp, frame: bytes, in_port: int = 1):
    app.packet_in_handler(fake_ryu.EventOFPPacketIn(
        SimpleNamespace(data=frame, match={"in_port": in_port}, datapath=dp)))


def _stats(app, fake_ryu, entries):
    app.flow_stats_handler(fake_ryu.EventOFPFlowStatsReply(
        SimpleNamespace(body=entries, datapath=None)))


def _entry(fake_ryu, cookie, src, dst, sport, dport, pkts, pps_bytes=74):
    return fake_ryu.FlowStatsEntry(
        cookie=cookie,
        match={"dl_type": 0x0800, "nw_proto": 17, "nw_src": src, "nw_dst": dst,
               "tp_src": sport, "tp_dst": dport},
        packet_count=pkts,
        byte_count=pkts * pps_bytes,
    )


def _flow_mods(dp, fake_ryu, priority):
    return [m for m in dp.sent
            if isinstance(m, fake_ryu.OFPFlowMod) and m.priority == priority]


# --------------------------------------------------------------------------- #
def test_switch_features_installs_table_miss(fake_ryu, monkeypatch, tmp_path):
    app, _, _ = _load_app(fake_ryu, monkeypatch, tmp_path)
    dp = _connected(app, fake_ryu)
    miss = _flow_mods(dp, fake_ryu, 0)
    assert len(miss) == 1
    out = miss[0].instructions[0].actions[0]
    assert out.port == dp.ofproto.OFPP_CONTROLLER


def test_packet_in_installs_bidirectional_rules(fake_ryu, monkeypatch, tmp_path):
    app, _, _ = _load_app(fake_ryu, monkeypatch, tmp_path)
    dp = _connected(app, fake_ryu)
    frame = fake_ryu.build_frame("10.0.0.1", "10.0.0.2", 50000, 9000)
    _packet_in(app, fake_ryu, dp, frame, in_port=1)

    flows = _flow_mods(dp, fake_ryu, 100)
    assert len(flows) == 2
    fwd, rev = flows
    assert fwd.match["nw_src"] == "10.0.0.1" and fwd.match["nw_dst"] == "10.0.0.2"
    assert fwd.match["tp_src"] == 50000 and fwd.match["tp_dst"] == 9000
    assert rev.match["nw_src"] == "10.0.0.2" and rev.match["tp_dst"] == 50000
    assert fwd.cookie == rev.cookie == 1
    assert fwd.idle_timeout > 0 and fwd.hard_timeout > 0

    packet_outs = [m for m in dp.sent if isinstance(m, fake_ryu.OFPPacketOut)]
    assert packet_outs and packet_outs[-1].actions[0].port == dp.ofproto.OFPP_FLOOD
    assert "17/10.0.0.1:50000->10.0.0.2:9000" in app.key_cookies


def test_learned_ports_used_instead_of_flood(fake_ryu, monkeypatch, tmp_path):
    app, _, _ = _load_app(fake_ryu, monkeypatch, tmp_path)
    dp = _connected(app, fake_ryu)
    _packet_in(app, fake_ryu, dp,
               fake_ryu.build_frame("10.0.0.1", "10.0.0.2", 50000, 9000), in_port=1)
    _packet_in(app, fake_ryu, dp,
               fake_ryu.build_frame("10.0.0.2", "10.0.0.1", 9000, 40000), in_port=2)
    flows = _flow_mods(dp, fake_ryu, 100)
    assert len(flows) == 4                      # second flow, still paired cookies
    assert len(app.key_cookies) == 2
    last_out = [m for m in dp.sent if isinstance(m, fake_ryu.OFPPacketOut)][-1]
    assert last_out.actions[0].port == 1        # h1's learned port, not flood


def test_reverse_packet_in_reuses_existing_flow(fake_ryu, monkeypatch, tmp_path):
    app, _, _ = _load_app(fake_ryu, monkeypatch, tmp_path)
    dp = _connected(app, fake_ryu)
    _packet_in(app, fake_ryu, dp,
               fake_ryu.build_frame("10.0.0.1", "10.0.0.2", 50000, 9000), in_port=1)
    _packet_in(app, fake_ryu, dp,
               fake_ryu.build_frame("10.0.0.2", "10.0.0.1", 9000, 50000), in_port=2)
    assert len(app.key_cookies) == 1            # canonical initiator preserved
    mods = _flow_mods(dp, fake_ryu, 100)
    assert len(mods) == 4                        # re-install overwrites, same cookie
    assert {m.cookie for m in mods} == {1}


def test_arp_is_flooded_and_never_tracked(fake_ryu, monkeypatch, tmp_path):
    app, _, _ = _load_app(fake_ryu, monkeypatch, tmp_path)
    dp = _connected(app, fake_ryu)
    arp = b"\xff" * 6 + b"\x00" * 6 + struct.pack("!H", 0x0806) + b"\x00" * 28
    _packet_in(app, fake_ryu, dp, arp)
    assert _flow_mods(dp, fake_ryu, 100) == []
    assert app.engine.flows == {}


def test_attack_detection_test_mode_logs_without_blocking(fake_ryu, monkeypatch, tmp_path):
    app, clock, events_path = _load_app(fake_ryu, monkeypatch, tmp_path, test_mode=True)
    dp = _connected(app, fake_ryu)
    _packet_in(app, fake_ryu, dp,
               fake_ryu.build_frame("10.0.0.3", "10.0.0.2", 40000, 9000), in_port=3)
    cookie = next(iter(app.key_cookies.values()))

    _stats(app, fake_ryu, [
        _entry(fake_ryu, cookie, "10.0.0.3", "10.0.0.2", 40000, 9000, 4000),
        _entry(fake_ryu, cookie, "10.0.0.2", "10.0.0.3", 9000, 40000, 100),
    ])
    clock["t"] = 1002.0
    _stats(app, fake_ryu, [
        _entry(fake_ryu, cookie, "10.0.0.3", "10.0.0.2", 40000, 9000, 5000),
        _entry(fake_ryu, cookie, "10.0.0.2", "10.0.0.3", 9000, 40000, 150),
    ])

    assert app.engine.counters["log_only"] == 1
    assert app.engine.counters["blocked"] == 0
    assert _flow_mods(dp, fake_ryu, 200) == []          # no drop rules in test mode
    events = [json.loads(l) for l in events_path.read_text(encoding="utf-8").splitlines()]
    decisions = [e for e in events if e.get("type") == "decision"]
    assert len(decisions) == 1
    assert decisions[0]["action"] == "log_only"
    assert decisions[0]["classification"]["detector"] == "static_threshold"
    assert decisions[0]["classification"]["batch_size"] == 1


def test_real_mode_installs_symmetric_drop_rules(fake_ryu, monkeypatch, tmp_path):
    app, clock, _ = _load_app(fake_ryu, monkeypatch, tmp_path, test_mode=False)
    dp = _connected(app, fake_ryu)
    _packet_in(app, fake_ryu, dp,
               fake_ryu.build_frame("10.0.0.3", "10.0.0.2", 40000, 9000), in_port=3)
    cookie = next(iter(app.key_cookies.values()))

    _stats(app, fake_ryu, [
        _entry(fake_ryu, cookie, "10.0.0.3", "10.0.0.2", 40000, 9000, 4000),
        _entry(fake_ryu, cookie, "10.0.0.2", "10.0.0.3", 9000, 40000, 100),
    ])
    clock["t"] = 1002.0
    _stats(app, fake_ryu, [
        _entry(fake_ryu, cookie, "10.0.0.3", "10.0.0.2", 40000, 9000, 5000),
        _entry(fake_ryu, cookie, "10.0.0.2", "10.0.0.3", 9000, 40000, 150),
    ])

    drops = _flow_mods(dp, fake_ryu, 200)
    assert len(drops) == 2
    for drop in drops:
        assert drop.cookie == cookie | (1 << 62)
        assert drop.instructions[0].actions == []
        assert drop.hard_timeout == 30 and drop.idle_timeout == 0
    assert app.engine.counters["blocked"] == 1

    # switch reports the drop rule counters back -> engine records evidence
    _stats(app, fake_ryu, [
        fake_ryu.FlowStatsEntry(cookie | (1 << 62),
                                {"nw_src": "10.0.0.3", "nw_dst": "10.0.0.2"},
                                packet_count=1234, byte_count=1234 * 74),
    ])
    assert app.engine.blocked_rules[next(iter(app.engine.flows))] == 1234


def test_dhcp_flow_is_never_blocked(fake_ryu, monkeypatch, tmp_path):
    app, clock, _ = _load_app(fake_ryu, monkeypatch, tmp_path, test_mode=False)
    dp = _connected(app, fake_ryu)
    _packet_in(app, fake_ryu, dp,
               fake_ryu.build_frame("10.0.0.3", "10.0.0.2", 68, 67), in_port=3)
    cookie = next(iter(app.key_cookies.values()))
    _stats(app, fake_ryu, [
        _entry(fake_ryu, cookie, "10.0.0.3", "10.0.0.2", 68, 67, 4000),
    ])
    clock["t"] = 1002.0
    _stats(app, fake_ryu, [
        _entry(fake_ryu, cookie, "10.0.0.3", "10.0.0.2", 68, 67, 5000),
    ])
    assert app.engine.counters["attack_flows"] == 1       # flagged...
    assert app.engine.counters["blocked"] == 0            # ...but never blocked
    assert _flow_mods(dp, fake_ryu, 200) == []


def test_unrelated_cookies_are_ignored(fake_ryu, monkeypatch, tmp_path):
    app, _, _ = _load_app(fake_ryu, monkeypatch, tmp_path)
    dp = _connected(app, fake_ryu)
    _stats(app, fake_ryu, [
        fake_ryu.FlowStatsEntry(0, {}, 1, 1),             # table-miss rule
        _entry(fake_ryu, 99, "10.0.0.9", "10.0.0.8", 1, 2, 100),   # unknown cookie
    ])
    assert app.engine.flows == {}
    assert app.engine.counters["flows_seen"] == 0
