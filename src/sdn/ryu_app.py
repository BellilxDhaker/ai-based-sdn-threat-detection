"""Ryu OpenFlow application — thin adapter around the framework-agnostic engine.

Pipeline per tick:
  packet-in  -> install forward+reverse per-flow rules (cookies) + forward packet
  stats poll -> pair both directions per cookie -> FlowEngine.observe()
  engine tick -> classify batch -> mitigation decision
  block       -> high-priority drop rules (self-expiring, deduplicated, rate-limited)

Safety: TEST MODE is the default (log-only). Enable real blocking with
SDN_TEST_MODE=0. Select the non-AI baseline with SDN_DETECTOR=threshold.

Run (from the repository root, Linux only):
    PYTHONPATH=. ryu-manager src/sdn/ryu_app.py
"""
from __future__ import annotations

import os
import pathlib
import sys

_ROOT = str(pathlib.Path(__file__).resolve().parents[2])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import json  # noqa: E402
import time  # noqa: E402
from typing import Any  # noqa: E402

from ryu.base import app_manager  # noqa: E402
from ryu.controller import ofp_event  # noqa: E402
from ryu.controller.handler import MAIN_DISPATCHER, hub, set_ev_cls  # noqa: E402
from ryu.lib.packet import ethernet, ipv4, packet, tcp, udp  # noqa: E402
from ryu.ofproto import ofproto_v1_3  # noqa: E402

from src.config import load_config, resolve_path  # noqa: E402
from src.evaluation.baselines import ThresholdDetector  # noqa: E402
from src.models.inference import ModelBundle  # noqa: E402
from src.sdn.engine import (  # noqa: E402
    FlowEngine,
    FlowKey,
    FlowStatsUpdate,
    JsonlEventSink,
    RFDetector,
    StaticDetector,
)
from src.sdn.mitigation import MitigationPolicy  # noqa: E402

BLOCK_BIT = 1 << 62
PRIORITY_MISS = 0
PRIORITY_FLOW = 100
PRIORITY_DROP = 200


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


class SDNAnomalyApp(app_manager.RyuApp):
    """Detection + mitigation controller for the isolated Mininet testbed."""

    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.cfg = load_config("sdn")
        self._setup()

    # ------------------------------------------------------------------ #
    def _setup(self) -> None:
        det_cfg = self.cfg["detector"]
        source = os.environ.get("SDN_DETECTOR", det_cfg.get("source", "model"))
        if source == "threshold":
            payload = json.loads(resolve_path(det_cfg["threshold_path"]).read_text(encoding="utf-8"))
            detector = StaticDetector(
                ThresholdDetector(
                    float(payload["pps_threshold"]),
                    float(payload["bps_threshold"]),
                    method=str(payload.get("method", "calibrated")),
                )
            )
        else:
            detector = RFDetector(
                ModelBundle.load(
                    model_path=det_cfg["model_path"],
                    spec_path=det_cfg["feature_spec_path"],
                )
            )

        policy_cfg = {
            **self.cfg["mitigation"],
            "min_confidence": self.cfg["detector"].get("min_confidence", 0.70),
            "enabled": _env_flag("SDN_MITIGATION", bool(self.cfg["mitigation"].get("enabled", True))),
            "test_mode": _env_flag("SDN_TEST_MODE", bool(self.cfg["mitigation"].get("test_mode", True))),
        }
        self.policy = MitigationPolicy(policy_cfg)
        log_path = os.environ.get("SDN_EVENT_LOG") or self.cfg["logging"]["file"]
        self.event_sink = JsonlEventSink(resolve_path(log_path))

        m = self.cfg["measurement"]
        self.engine = FlowEngine(
            detector=detector,
            policy=self.policy,
            poll_interval_sec=float(m["poll_interval_sec"]),
            min_packets=int(m["min_packets"]),
            min_observable_sec=float(m["min_observable_sec"]),
            idle_finalize_sec=float(m["idle_finalize_sec"]),
            max_window_sec=float(m["max_window_sec"]),
            max_tracked_flows=int(self.cfg["mitigation"].get("max_tracked_flows", 2000)),
            l2_header_bytes=int(self.cfg.get("flow_alignment", {}).get("l2_header_bytes", 14)),
            emit=self._emit,
        )
        self.poll_interval = float(m["poll_interval_sec"])
        self.flow_idle_timeout = int(m["flow_idle_timeout_sec"])
        self.flow_hard_timeout = int(m["flow_hard_timeout_sec"])

        self.datapaths: dict[int, Any] = {}
        self._dp: Any | None = None
        self.learned: dict[int, dict[str, int]] = {}     # dpid -> ip -> port
        self.cookie_keys: dict[int, FlowKey] = {}        # cookie -> canonical key
        self.key_cookies: dict[str, int] = {}            # flow_id -> cookie
        self.cookie_ids: dict[int, str] = {}             # cookie -> flow_id
        self._next_cookie = 1
        self._started = time.time()
        hub.spawn(self._stats_loop)
        self.logger.info(
            "SDN app ready | detector=%s | mitigation=%s | test_mode=%s | log=%s",
            detector.name, self.policy.enabled, self.policy.test_mode, log_path,
        )

    def _emit(self, event: dict[str, Any]) -> None:
        try:
            self.event_sink(event)
        except Exception as exc:                          # logging never breaks control
            self.logger.error("event sink failure: %s", exc)

    # ------------------------------------------------------------------ #
    # Switch lifecycle
    # ------------------------------------------------------------------ #
    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, MAIN_DISPATCHER)
    def switch_features_handler(self, ev: Any) -> None:
        msg = ev.msg
        dp = msg.datapath
        parser = dp.ofproto_parser
        ofproto = dp.ofproto
        self.datapaths[dp.id] = dp
        self._dp = dp
        self.learned.setdefault(dp.id, {})
        actions = [parser.OFPActionOutput(ofproto.OFPP_CONTROLLER,
                                          max_len=ofproto.OFPCML_NO_BUFFER)]
        inst = [parser.OFPInstructionActions(ofproto.OFPIT_APPLY_ACTIONS, actions)]
        dp.send_msg(parser.OFPFlowMod(datapath=dp, priority=PRIORITY_MISS,
                                      match=parser.OFPMatch(), instructions=inst))
        self.logger.info("switch %s connected", dp.id)

    @set_ev_cls(ofp_event.EventOFPErrorMsg, MAIN_DISPATCHER)
    def error_handler(self, ev: Any) -> None:
        msg = ev.msg
        self.logger.error("OpenFlow error type=%s code=%s",
                          msg.type, msg.code)

    # ------------------------------------------------------------------ #
    # Packet-in
    # ------------------------------------------------------------------ #
    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def packet_in_handler(self, ev: Any) -> None:
        try:
            self._handle_packet_in(ev)
        except Exception as exc:                          # controller must stay alive
            self._emit({"type": "error", "flow_id": None,
                        "detail": f"packet-in failure: {exc}", "at": time.time()})
            self.logger.error("packet-in failure: %s", exc)

    def _handle_packet_in(self, ev: Any) -> None:
        msg = ev.msg
        dp = msg.datapath
        ofproto = dp.ofproto
        parser = dp.ofproto_parser
        pkt = packet.Packet(msg.data)
        eth = pkt.get_protocol(ethernet.ethernet)
        in_port = msg.match["in_port"]

        # ARP / IPv6: forward transparently, never tracked, never blocked.
        if eth is None or eth.ethertype != ethernet.ETH_TYPE_IP:
            self._send_out(dp, ofproto, parser, msg, [parser.OFPActionOutput(ofproto.OFPP_FLOOD)])
            return

        ip = pkt.get_protocol(ipv4.ipv4)
        if ip is None:
            self._send_out(dp, ofproto, parser, msg, [parser.OFPActionOutput(ofproto.OFPP_FLOOD)])
            return

        self._dp = dp
        ports = self.learned.setdefault(dp.id, {})
        ports[ip.src] = in_port

        src_port = dst_port = 0
        tcpp = pkt.get_protocol(tcp.tcp)
        udpp = pkt.get_protocol(udp.udp)
        if tcpp is not None:
            src_port, dst_port = int(tcpp.src), int(tcpp.dst)
        elif udpp is not None:
            src_port, dst_port = int(udpp.src), int(udpp.dst)

        fwd_key = FlowKey(ip_proto=int(ip.proto), src_ip=ip.src, src_port=src_port,
                          dst_ip=ip.dst, dst_port=dst_port)
        rev_key = FlowKey(ip_proto=int(ip.proto), src_ip=ip.dst, src_port=dst_port,
                          dst_ip=ip.src, dst_port=src_port)
        key, cookie = None, None
        for candidate in (fwd_key, rev_key):
            cookie = self.key_cookies.get(candidate.flow_id)
            if cookie is not None:
                key = candidate
                break
        if cookie is None:
            key = fwd_key
            cookie = self._next_cookie
            self._next_cookie += 1
            self.key_cookies[key.flow_id] = cookie
            self.cookie_keys[cookie] = key
            self.cookie_ids[cookie] = key.flow_id
            fwd_out, rev_out = ports.get(ip.dst, ofproto.OFPP_FLOOD), in_port
            self._install_flow(dp, parser, ofproto, key, cookie, fwd_out, rev_out)
            self.logger.info("new flow %s (cookie=%s)", key.flow_id, cookie)
        else:
            # rule expired while the flow continued -> re-install both directions
            self._install_flow(
                dp, parser, ofproto, key, cookie,
                ports.get(key.dst_ip, ofproto.OFPP_FLOOD),
                ports.get(key.src_ip, ofproto.OFPP_FLOOD),
            )

        self._send_out(dp, ofproto, parser, msg,
                       [parser.OFPActionOutput(ports.get(ip.dst, ofproto.OFPP_FLOOD))])

    # ------------------------------------------------------------------ #
    def _match_for(self, parser: Any, key: FlowKey, reverse: bool) -> Any:
        src_ip, dst_ip = (key.dst_ip, key.src_ip) if reverse else (key.src_ip, key.dst_ip)
        src_port, dst_port = (key.dst_port, key.src_port) if reverse else (key.src_port, key.dst_port)
        fields: dict[str, Any] = {
            "dl_type": 0x0800,                          # ETH_TYPE_IP
            "nw_proto": key.ip_proto,
            "nw_src": src_ip,
            "nw_dst": dst_ip,
        }
        if key.ip_proto in (6, 17):                 # TCP/UDP carry ports
            fields["tp_src"] = src_port
            fields["tp_dst"] = dst_port
        return parser.OFPMatch(**fields)

    def _install_flow(self, dp: Any, parser: Any, ofproto: Any,
                      key: FlowKey, cookie: int, fwd_out: int, rev_out: int) -> None:
        for reverse, out_port in ((False, fwd_out), (True, rev_out)):
            actions = [parser.OFPActionOutput(out_port)]
            dp.send_msg(parser.OFPFlowMod(
                datapath=dp, cookie=cookie, priority=PRIORITY_FLOW,
                idle_timeout=self.flow_idle_timeout, hard_timeout=self.flow_hard_timeout,
                match=self._match_for(parser, key, reverse),
                instructions=[parser.OFPInstructionActions(ofproto.OFPIT_APPLY_ACTIONS, actions)],
            ))

    def _send_out(self, dp: Any, ofproto: Any, parser: Any, msg: Any, actions: list) -> None:
        dp.send_msg(parser.OFPPacketOut(
            datapath=dp, buffer_id=ofproto.OFP_NO_BUFFER, in_port=msg.match["in_port"],
            actions=actions, data=msg.data,
        ))

    # ------------------------------------------------------------------ #
    # Statistics polling
    # ------------------------------------------------------------------ #
    def _stats_loop(self) -> None:
        while True:
            hub.sleep(self.poll_interval)
            for dp in list(self.datapaths.values()):
                parser = dp.ofproto_parser
                req = parser.OFPFlowStatsRequest(
                    self, table_id=0, out_port=dp.ofproto.OFPP_ANY,
                    out_group=dp.ofproto.OFPG_ANY, cookie=0, cookie_mask=0,
                    match=parser.OFPMatch(),
                )
                dp.send_msg(req)

    @set_ev_cls(ofp_event.EventOFPFlowStatsReply, MAIN_DISPATCHER)
    def flow_stats_handler(self, ev: Any) -> None:
        try:
            self._handle_flow_stats(ev)
        except Exception as exc:
            self._emit({"type": "error", "flow_id": None,
                        "detail": f"stats failure: {exc}", "at": time.time()})
            self.logger.error("stats failure: %s", exc)

    def _handle_flow_stats(self, ev: Any) -> None:
        groups: dict[int, list[Any]] = {}
        for st in ev.msg.body:
            cookie = int(st.cookie)
            if cookie == 0:
                continue
            if cookie & BLOCK_BIT:
                base = cookie & ~BLOCK_BIT
                flow_id = self.cookie_ids.get(base)
                if flow_id:
                    self.engine.note_blocked_stats(flow_id, int(st.packet_count))
                continue
            groups.setdefault(cookie, []).append(st)

        updates = []
        for cookie, entries in groups.items():
            key = self.cookie_keys.get(cookie)
            if key is None:
                continue
            fwd = bwd = (0, 0)
            for e in entries:
                try:
                    is_fwd = e.match["nw_src"] == key.src_ip
                except (KeyError, TypeError):
                    continue
                pair = (int(e.packet_count), int(e.byte_count))
                if is_fwd:
                    fwd = max(fwd, pair)
                else:
                    bwd = max(bwd, pair)
            updates.append(FlowStatsUpdate(
                key=key, fwd_pkts=fwd[0], fwd_bytes=fwd[1],
                bwd_pkts=bwd[0], bwd_bytes=bwd[1],
            ))

        if updates:
            self.engine.observe(updates)
        for decision in self.engine.tick():
            if decision.action == "block":
                self._install_block(decision)

    # ------------------------------------------------------------------ #
    # Mitigation
    # ------------------------------------------------------------------ #
    def _install_block(self, decision: Any) -> None:
        dp = self._dp
        if dp is None:
            self.logger.error("no datapath available to block %s", decision.flow_id)
            return
        parser = dp.ofproto_parser
        ofproto = dp.ofproto
        base_cookie = self.key_cookies.get(decision.flow_id, 0)
        for reverse in (False, True):
            dp.send_msg(parser.OFPFlowMod(
                datapath=dp, cookie=base_cookie | BLOCK_BIT, priority=PRIORITY_DROP,
                hard_timeout=decision.hard_timeout, idle_timeout=0,
                match=self._match_for(parser, decision.key, reverse),
                instructions=[parser.OFPInstructionActions(ofproto.OFPIT_APPLY_ACTIONS, [])],
            ))
        self.logger.warning(
            "BLOCKED %s for %ss (%s) | P(attack)=%s",
            decision.flow_id, decision.hard_timeout, decision.detail,
            decision.classification.get("proba"),
        )
