"""Mitigation policy: block decisions with safety guards.

Guards implemented here (unit-tested without any SDN dependency):
  * mitigation can be disabled or run in TEST MODE (log-only, no blocking)
  * minimum confidence before any action
  * per-flow deduplication (a flow is blocked at most once per block window)
  * rate limit on new block rules (rules/minute)
  * protected hosts + broadcast/multicast + DHCP are never blocked
  * every block rule self-expires (block_hard_timeout_sec)
  * explicit unblock (used by experiments and by hand during demos)
"""
from __future__ import annotations

import ipaddress
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

from src.sdn.engine import FlowKey

NEVER_BLOCK_DST_PORTS = {67, 68}          # DHCP client/server
_NEVER_BLOCK_NETWORKS = [
    ipaddress.ip_network("224.0.0.0/4"),  # IPv4 multicast
    ipaddress.ip_network("255.255.255.255/32"),
    ipaddress.ip_network("ff02::/16"),     # IPv6 link-local multicast (ND)
]


@dataclass(frozen=True)
class BlockAction:
    flow_id: str
    key: FlowKey
    hard_timeout: int
    reason: str
    test_mode: bool


class MitigationPolicy:
    """Decides what to do with a 'suspicious' classification."""

    def __init__(
        self,
        cfg: dict[str, Any],
        now_fn: Callable[[], float] = time.monotonic,
        clock: Callable[[], float] = time.time,
    ):
        self.enabled = bool(cfg.get("enabled", True))
        self.test_mode = bool(cfg.get("test_mode", True))
        self.min_confidence = float(cfg.get("min_confidence", 0.70))
        self.max_blocks_per_minute = int(cfg.get("max_blocks_per_minute", 30))
        self.block_hard_timeout = int(cfg.get("block_hard_timeout_sec", 30))
        self.protected_hosts = {str(h) for h in cfg.get("protected_hosts", []) or []}
        self._now = now_fn
        self._clock = clock
        self._blocked_until: dict[str, float] = {}   # flow_id -> monotonic expiry
        self._block_timestamps: deque[float] = deque()

    # ------------------------------------------------------------------ #
    def is_protected(self, key: FlowKey) -> str | None:
        """Return a reason string when the flow must never be blocked."""
        if key.src_ip in self.protected_hosts or key.dst_ip in self.protected_hosts:
            return "protected_host"
        if key.dst_port in NEVER_BLOCK_DST_PORTS:
            return "dhcp_never_blocked"
        for addr in (key.src_ip, key.dst_ip):
            try:
                ip = ipaddress.ip_address(addr)
            except ValueError:
                return "invalid_address"
            if ip.is_multicast or ip.is_unspecified or ip.is_reserved:
                return "multicast_or_reserved"
            for net in _NEVER_BLOCK_NETWORKS:
                if ip.version == net.version and ip in net:
                    return "multicast_or_reserved"
        return None

    # ------------------------------------------------------------------ #
    def decide(
        self,
        flow_id: str,
        key: FlowKey,
        proba: float | None,
        reason: str = "classifier",
    ) -> tuple[str, str]:
        """Return ``(action, detail)`` with action in {block, log_only, none}."""
        now = self._now()
        if not self.enabled:
            return "none", "mitigation_disabled"
        if proba is not None and proba < self.min_confidence:
            return "none", f"below_min_confidence({proba:.3f}<{self.min_confidence})"

        protected = self.is_protected(key)
        if protected:
            return "none", protected

        if flow_id in self._blocked_until:
            if now < self._blocked_until[flow_id]:
                return "none", "already_blocked"
            self._blocked_until.pop(flow_id, None)

        cutoff = now - 60.0
        while self._block_timestamps and self._block_timestamps[0] < cutoff:
            self._block_timestamps.popleft()
        if len(self._block_timestamps) >= self.max_blocks_per_minute:
            return "none", "rate_limited"

        if self.test_mode:
            self._blocked_until[flow_id] = now + self.block_hard_timeout
            self._block_timestamps.append(now)
            return "log_only", f"{reason}: would block (test mode)"

        self._blocked_until[flow_id] = now + self.block_hard_timeout
        self._block_timestamps.append(now)
        return "block", reason

    def make_action(self, flow_id: str, key: FlowKey, detail: str) -> BlockAction:
        return BlockAction(
            flow_id=flow_id,
            key=key,
            hard_timeout=self.block_hard_timeout,
            reason=detail,
            test_mode=self.test_mode,
        )

    def unblock(self, flow_id: str) -> None:
        """Explicit release (safety valve for the operator / experiments)."""
        self._blocked_until.pop(flow_id, None)

    @property
    def blocked_count(self) -> int:
        return len(self._blocked_until)
