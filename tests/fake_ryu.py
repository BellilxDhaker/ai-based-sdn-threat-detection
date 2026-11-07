"""Minimal in-process stand-in for the Ryu API surface used by src.sdn.ryu_app.

Registered into ``sys.modules`` by the ``fake_ryu`` pytest fixture, which lets
the real controller logic (packet-in, stats pairing, mitigation, cookies) run
as ordinary unit tests on any platform — no Ryu, OVS or root required.

Only the behaviours the application actually touches are implemented; nothing
is simulated beyond that.
"""
from __future__ import annotations

import logging
import socket
import struct
import sys
import types
from types import SimpleNamespace

MAIN_DISPATCHER = "main"

# --------------------------------------------------------------------------- #
# Base app + decorators
# --------------------------------------------------------------------------- #
class RyuApp:
    def __init__(self, *args, **kwargs):
        self.logger = logging.getLogger("fake-ryu")


def set_ev_cls(event_cls, dispatcher):
    def deco(fn):
        fn._event = event_cls
        fn._dispatcher = dispatcher
        return fn
    return deco


class _Hub:
    @staticmethod
    def sleep(_seconds):
        return None          # the stats loop never runs in unit tests

    @staticmethod
    def spawn(fn):
        return fn            # do NOT execute (it is an infinite loop)


hub = _Hub()


# --------------------------------------------------------------------------- #
# Event classes
# --------------------------------------------------------------------------- #
class _Event:
    def __init__(self, msg=None):
        self.msg = msg


EventOFPSwitchFeatures = type("EventOFPSwitchFeatures", (_Event,), {})
EventOFPPacketIn = type("EventOFPPacketIn", (_Event,), {})
EventOFPFlowStatsReply = type("EventOFPFlowStatsReply", (_Event,), {})
EventOFPErrorMsg = type("EventOFPErrorMsg", (_Event,), {})


# --------------------------------------------------------------------------- #
# Protocol constants (subset of ofproto_v1_3)
# --------------------------------------------------------------------------- #
def _build_ofproto_v1_3():
    mod = types.ModuleType("ryu.ofproto.ofproto_v1_3")
    mod.OFP_VERSION = 0x04
    mod.OFPP_ANY = 0xFFFFFFFF
    mod.OFPG_ANY = 0xFFFFFFFF
    mod.OFPP_FLOOD = 0xFFFFFFFB
    mod.OFPP_CONTROLLER = 0xFFFFFFFD
    mod.OFPCML_NO_BUFFER = 0xFFFF
    mod.OFP_NO_BUFFER = 0xFFFFFFFF
    mod.OFPIT_APPLY_ACTIONS = 4
    mod.OFPPROTO_IP = 6
    return mod


# --------------------------------------------------------------------------- #
# Packet parsing (Ethernet + IPv4 + TCP/UDP) sufficient for packet-in tests
# --------------------------------------------------------------------------- #
class Ethernet:
    ETH_TYPE_IP = 0x0800
    ETH_TYPE_ARP = 0x0806

    def __init__(self, dst=None, src=None, ethertype=None):
        self.dst = dst
        self.src = src
        self.ethertype = ethertype


class IPv4:
    def __init__(self, src=None, dst=None, proto=None):
        self.src = src
        self.dst = dst
        self.proto = proto


class TCP:
    def __init__(self, src=None, dst=None):
        self.src = src
        self.dst = dst


class UDP:
    def __init__(self, src=None, dst=None):
        self.src = src
        self.dst = dst


class Packet:
    """Parses just enough of an Ethernet frame for the application's needs."""

    def __init__(self, data=None):
        self._protocols: list = []
        if not data:
            return
        if len(data) < 14:
            return
        ethertype = struct.unpack("!H", data[12:14])[0]
        self._protocols.append(Ethernet(
            dst=data[0:6].hex(), src=data[6:12].hex(), ethertype=ethertype,
        ))
        if ethertype != Ethernet.ETH_TYPE_IP or len(data) < 34:
            return
        ip = data[14:]
        ihl = (ip[0] & 0x0F) * 4
        proto = ip[9]
        src = socket.inet_ntoa(ip[12:16])
        dst = socket.inet_ntoa(ip[16:20])
        self._protocols.append(IPv4(src=src, dst=dst, proto=proto))
        transport = ip[ihl:]
        if proto in (6, 17) and len(transport) >= 4:
            sport, dport = struct.unpack("!HH", transport[0:4])
            cls = TCP if proto == 6 else UDP
            self._protocols.append(cls(src=sport, dst=dport))

    def get_protocol(self, cls):
        for p in self._protocols:
            if isinstance(p, cls):
                return p
        return None


def build_frame(src_ip: str, dst_ip: str, src_port: int, dst_port: int,
                proto: int = 17, payload_len: int = 8) -> bytes:
    """Craft an Ethernet/IPv4/TCP-or-UDP frame for packet-in tests."""
    eth = b"\xff" * 6 + b"\x00" * 6 + struct.pack("!H", 0x0800)
    if proto == 17:
        udp_len = 8 + payload_len
        transport = struct.pack("!HHHH", src_port, dst_port, udp_len, 0) + b"\x00" * payload_len
    elif proto == 6:
        transport = (struct.pack("!HHIIHHHH", src_port, dst_port, 0, 0, 0x5018, 8192, 0, 0)
                     + b"\x00" * payload_len)
    else:
        transport = b"\x08\x00\x00\x00" + b"\x00" * 4  # ICMP echo request-ish
    total_len = 20 + len(transport)
    ip = struct.pack(
        "!BBHHHBBH4s4s",
        0x45, 0, total_len, 0, 0, 64, proto, 0,
        socket.inet_aton(src_ip), socket.inet_aton(dst_ip),
    )
    return eth + ip + transport


# --------------------------------------------------------------------------- #
# OpenFlow message stand-ins
# --------------------------------------------------------------------------- #
class OFPMatch:
    def __init__(self, **kwargs):
        self.fields = dict(kwargs)

    def __getitem__(self, key):
        return self.fields[key]

    def get(self, key, default=None):
        return self.fields.get(key, default)

    def __contains__(self, key):
        return key in self.fields


class OFPActionOutput:
    def __init__(self, port, max_len=None):
        self.port = port
        self.max_len = max_len


class OFPInstructionActions:
    def __init__(self, type_, actions):
        self.type = type_
        self.actions = list(actions)


class OFPFlowMod:
    def __init__(self, datapath=None, cookie=0, priority=0, idle_timeout=0,
                 hard_timeout=0, match=None, instructions=None, **_kw):
        self.datapath = datapath
        self.cookie = cookie
        self.priority = priority
        self.idle_timeout = idle_timeout
        self.hard_timeout = hard_timeout
        self.match = match or OFPMatch()
        self.instructions = instructions or []


class OFPPacketOut:
    def __init__(self, datapath=None, buffer_id=0, in_port=0, actions=None, data=None, **_kw):
        self.datapath = datapath
        self.buffer_id = buffer_id
        self.in_port = in_port
        self.actions = actions or []
        self.data = data


class OFPFlowStatsRequest:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs


class FakeParser:
    OFPMatch = OFPMatch
    OFPActionOutput = OFPActionOutput
    OFPInstructionActions = OFPInstructionActions
    OFPFlowMod = OFPFlowMod
    OFPPacketOut = OFPPacketOut
    OFPFlowStatsRequest = OFPFlowStatsRequest


class FakeDatapath:
    def __init__(self, dpid: int = 1):
        self.id = dpid
        self.ofproto = _build_ofproto_v1_3()
        self.ofproto_parser = FakeParser()
        self.sent: list = []

    def send_msg(self, msg):
        self.sent.append(msg)


class FlowStatsEntry:
    """One OVS flow entry as it appears in an OpenFlow stats reply."""

    def __init__(self, cookie: int, match: dict, packet_count: int, byte_count: int):
        self.cookie = cookie
        self.match = OFPMatch(**match)
        self.packet_count = packet_count
        self.byte_count = byte_count


# --------------------------------------------------------------------------- #
# sys.modules installation
# --------------------------------------------------------------------------- #
_INSTALLED: list[str] = []


def install() -> None:
    """Register fake ``ryu.*`` modules (idempotent; skips if real Ryu exists)."""
    if "ryu" in sys.modules and not getattr(sys.modules["ryu"], "__fake__", False):
        return
    ofproto_v1_3 = _build_ofproto_v1_3()

    ryu = types.ModuleType("ryu"); ryu.__fake__ = True
    base = types.ModuleType("ryu.base")
    app_manager = types.ModuleType("ryu.base.app_manager")
    app_manager.RyuApp = RyuApp
    controller = types.ModuleType("ryu.controller")
    ofp_event = types.ModuleType("ryu.controller.ofp_event")
    for name in ("EventOFPSwitchFeatures", "EventOFPPacketIn",
                 "EventOFPFlowStatsReply", "EventOFPErrorMsg"):
        setattr(ofp_event, name, globals()[name])
    handler = types.ModuleType("ryu.controller.handler")
    handler.MAIN_DISPATCHER = MAIN_DISPATCHER
    handler.set_ev_cls = set_ev_cls
    handler.hub = hub
    lib = types.ModuleType("ryu.lib")
    packet_pkg = types.ModuleType("ryu.lib.packet")
    ethernet_mod = types.ModuleType("ryu.lib.packet.ethernet")
    ethernet_mod.ethernet = Ethernet
    ethernet_mod.ETH_TYPE_IP = Ethernet.ETH_TYPE_IP
    ethernet_mod.ETH_TYPE_ARP = Ethernet.ETH_TYPE_ARP
    ipv4_mod = types.ModuleType("ryu.lib.packet.ipv4")
    ipv4_mod.ipv4 = IPv4
    tcp_mod = types.ModuleType("ryu.lib.packet.tcp")
    tcp_mod.tcp = TCP
    udp_mod = types.ModuleType("ryu.lib.packet.udp")
    udp_mod.udp = UDP
    packet_mod = types.ModuleType("ryu.lib.packet.packet")
    packet_mod.Packet = Packet
    ofproto_pkg = types.ModuleType("ryu.ofproto")

    modules = {
        "ryu": ryu,
        "ryu.base": base,
        "ryu.base.app_manager": app_manager,
        "ryu.controller": controller,
        "ryu.controller.ofp_event": ofp_event,
        "ryu.controller.handler": handler,
        "ryu.lib": lib,
        "ryu.lib.packet": packet_pkg,
        "ryu.lib.packet.ethernet": ethernet_mod,
        "ryu.lib.packet.ipv4": ipv4_mod,
        "ryu.lib.packet.tcp": tcp_mod,
        "ryu.lib.packet.udp": udp_mod,
        "ryu.lib.packet.packet": packet_mod,
        "ryu.ofproto": ofproto_pkg,
        "ryu.ofproto.ofproto_v1_3": ofproto_v1_3,
    }
    base.app_manager = app_manager
    controller.ofp_event = ofp_event
    controller.handler = handler
    lib.packet = packet_pkg
    packet_pkg.ethernet = ethernet_mod
    packet_pkg.ipv4 = ipv4_mod
    packet_pkg.tcp = tcp_mod
    packet_pkg.udp = udp_mod
    packet_pkg.packet = packet_mod
    ofproto_pkg.ofproto_v1_3 = ofproto_v1_3

    _INSTALLED.clear()
    _INSTALLED.extend(modules)
    for name, mod in modules.items():
        sys.modules[name] = mod


def uninstall() -> None:
    for name in _INSTALLED:
        sys.modules.pop(name, None)
    _INSTALLED.clear()
