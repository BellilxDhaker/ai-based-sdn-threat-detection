"""SDN detection engine — framework-agnostic core of the Ryu application.

Responsibilities (pure Python, unit-testable without Mininet/Ryu):
  * accumulate bidirectional OpenFlow counters into per-flow state
  * enforce measurement windows (min packets / min observable / idle / max window)
  * build feature vectors with THE SAME functions used in training
  * classify pending flows in one micro-batch per tick (latency-efficient)
  * route attack classifications through the mitigation policy
  * emit structured events (JSONL-able) for experiments and the report

The Ryu adapter (src/sdn/ryu_app.py) only moves packets and counters in/out.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from src.features import (
    FEATURE_ORDER,
    build_feature_vector,
    primitives_from_openflow_stats,
    validate_feature_vector,
)


# --------------------------------------------------------------------------- #
# Data types
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class FlowKey:
    """Canonical five-tuple; source = flow initiator (first packet seen)."""

    ip_proto: int
    src_ip: str
    src_port: int
    dst_ip: str
    dst_port: int

    @property
    def flow_id(self) -> str:
        return f"{self.ip_proto}/{self.src_ip}:{self.src_port}->{self.dst_ip}:{self.dst_port}"


@dataclass(frozen=True)
class FlowStatsUpdate:
    """One logical flow as reported by the switch (both directions paired)."""

    key: FlowKey
    fwd_pkts: int
    fwd_bytes: int
    bwd_pkts: int
    bwd_bytes: int


@dataclass
class FlowState:
    key: FlowKey
    first_seen: float
    last_seen: float
    fwd_pkts: int = 0
    fwd_bytes: int = 0
    bwd_pkts: int = 0
    bwd_bytes: int = 0
    prev_fwd: tuple[int, int] | None = None
    prev_bwd: tuple[int, int] | None = None
    final: bool = False
    classifications: int = 0
    last_result: dict[str, Any] | None = None


@dataclass(frozen=True)
class Decision:
    flow_id: str
    key: FlowKey
    action: str                # block | log_only | none
    detail: str
    classification: dict[str, Any]
    hard_timeout: int
    at: float                  # wall-clock epoch


# --------------------------------------------------------------------------- #
# Detectors
# --------------------------------------------------------------------------- #
class RFDetector:
    """Random Forest micro-batch scorer (the AI component)."""

    name = "random_forest"

    def __init__(self, bundle: Any):
        self.bundle = bundle

    @property
    def threshold(self) -> float:
        return self.bundle.threshold

    def classify(self, rows: list[dict[str, float]]) -> list[tuple[int, float | None, float]]:
        """Returns [(label, proba, latency_ms_per_flow)] — one batched call."""
        X = np.asarray(rows, dtype=np.float64)
        t0 = time.perf_counter()
        proba = self.bundle.model.predict_proba(X)[:, 1]
        batch_ms = (time.perf_counter() - t0) * 1000.0
        per_flow = batch_ms / max(len(rows), 1)
        thr = self.bundle.threshold
        return [(int(p >= thr), float(p), per_flow) for p in proba]


class StaticDetector:
    """Rate-threshold scorer (non-AI comparison baseline)."""

    name = "static_threshold"

    def __init__(self, detector: Any):
        self.detector = detector

    @property
    def threshold(self) -> float | None:
        return None

    def classify(self, rows: list[dict[str, float]]) -> list[tuple[int, float | None, float]]:
        import pandas as pd

        t0 = time.perf_counter()
        X = pd.DataFrame(rows, columns=FEATURE_ORDER)
        labels = self.detector.predict_frame(X)
        batch_ms = (time.perf_counter() - t0) * 1000.0
        per_flow = batch_ms / max(len(rows), 1)
        return [(int(v), None, per_flow) for v in labels]


# --------------------------------------------------------------------------- #
# Event sinks
# --------------------------------------------------------------------------- #
class JsonlEventSink:
    """Append-only JSONL writer (one event per line)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, event: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, default=str) + "\n")


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #
class FlowEngine:
    def __init__(
        self,
        detector: Any,
        policy: Any,
        *,
        poll_interval_sec: float = 1.0,
        min_packets: int = 8,
        min_observable_sec: float = 1.0,
        idle_finalize_sec: float = 2.0,
        max_window_sec: float = 10.0,
        max_tracked_flows: int = 2000,
        l2_header_bytes: int = 14,
        now_fn: Callable[[], float] = time.monotonic,
        clock_fn: Callable[[], float] = time.time,
        emit: Callable[[dict[str, Any]], None] | None = None,
    ):
        self.detector = detector
        self.policy = policy
        self.min_packets = int(min_packets)
        self.min_observable_sec = float(min_observable_sec)
        self.idle_finalize_sec = float(idle_finalize_sec)
        self.max_window_sec = float(max_window_sec)
        self.max_tracked_flows = int(max_tracked_flows)
        self.l2_header_bytes = int(l2_header_bytes)
        self._now = now_fn
        self._clock = clock_fn
        self._emit = emit or (lambda event: None)
        self.flows: dict[str, FlowState] = {}
        self.blocked_rules: dict[str, int] = {}   # flow_id -> dropped packets seen
        self.counters = {
            "flows_seen": 0, "classified": 0, "attack_flows": 0,
            "blocked": 0, "log_only": 0, "errors": 0, "evicted": 0,
        }

    # --------------------------- accumulation ---------------------------- #
    @staticmethod
    def _delta(raw: tuple[int, int], prev: tuple[int, int] | None) -> tuple[int, int]:
        if prev is None:
            return raw[0], raw[1]
        if raw[0] >= prev[0] and raw[1] >= prev[1]:
            return raw[0] - prev[0], raw[1] - prev[1]
        return raw[0], raw[1]   # rule was re-installed: counters restarted

    def observe(self, updates: Iterable[FlowStatsUpdate], now: float | None = None) -> None:
        now = self._now() if now is None else now
        for u in updates:
            st = self.flows.get(u.key.flow_id)
            if st is None:
                if len(self.flows) >= self.max_tracked_flows:
                    self._evict()
                st = FlowState(key=u.key, first_seen=now, last_seen=now)
                self.flows[u.key.flow_id] = st
                self.counters["flows_seen"] += 1
            dpk, dby = self._delta((u.fwd_pkts, u.fwd_bytes), st.prev_fwd)
            dpk2, dby2 = self._delta((u.bwd_pkts, u.bwd_bytes), st.prev_bwd)
            st.prev_fwd = (u.fwd_pkts, u.fwd_bytes)
            st.prev_bwd = (u.bwd_pkts, u.bwd_bytes)
            st.fwd_pkts += dpk
            st.fwd_bytes += dby
            st.bwd_pkts += dpk2
            st.bwd_bytes += dby2
            if dpk or dby or dpk2 or dby2:
                st.last_seen = now

    def _evict(self) -> None:
        candidates = [s for s in self.flows.values() if s.final] or list(self.flows.values())
        victim = min(candidates, key=lambda s: s.last_seen)
        self.flows.pop(victim.key.flow_id, None)
        self.counters["evicted"] += 1
        self._emit({"type": "evicted", "flow_id": victim.key.flow_id, "at": self._clock()})

    # --------------------------- classification -------------------------- #
    def features_for(self, st: FlowState) -> dict[str, float]:
        dur = max(st.last_seen - st.first_seen, 0.0)
        prims = primitives_from_openflow_stats(
            duration_sec=dur,
            fwd_pkts=st.fwd_pkts,
            bwd_pkts=st.bwd_pkts,
            fwd_bytes=st.fwd_bytes,
            bwd_bytes=st.bwd_bytes,
            ip_proto=st.key.ip_proto,
            l2_header_bytes=self.l2_header_bytes,
        )
        return build_feature_vector(prims)

    def _eligible(self, st: FlowState, now: float) -> bool:
        if st.final:
            return False
        if (st.fwd_pkts + st.bwd_pkts) < self.min_packets:
            return False
        return (now - st.first_seen) >= self.min_observable_sec

    def _final_reason(self, st: FlowState, now: float) -> str | None:
        if st.final:
            return None
        idle = (now - st.last_seen) >= self.idle_finalize_sec
        age = (now - st.first_seen) >= self.max_window_sec
        if age:
            return "max_window"
        if idle and (now - st.first_seen) >= self.min_observable_sec:
            return "idle"
        return None

    def tick(self, now: float | None = None) -> list[Decision]:
        """Classify eligible flows (one micro-batch) and advance windows."""
        now = self._now() if now is None else now
        decisions: list[Decision] = []

        pending = [st for st in self.flows.values() if self._eligible(st, now)]
        if pending:
            rows: list[dict[str, float]] = []
            valid: list[FlowState] = []
            for st in pending:
                try:
                    rows.append(validate_feature_vector(self.features_for(st)))
                    valid.append(st)
                except (ValueError, KeyError) as exc:
                    self.counters["errors"] += 1
                    self._emit({
                        "type": "error", "flow_id": st.key.flow_id,
                        "detail": f"invalid features: {exc}", "at": self._clock(),
                    })
            if valid:
                try:
                    results = self.detector.classify(rows)
                except Exception as exc:  # classifier must never kill the loop
                    self.counters["errors"] += 1
                    self._emit({
                        "type": "error", "flow_id": None,
                        "detail": f"classifier failure: {exc}", "at": self._clock(),
                    })
                    results = []
                for st, (label, proba, latency_ms) in zip(valid, results):
                    st.classifications += 1
                    st.last_result = {
                        "label": label, "proba": proba,
                        "latency_ms": round(latency_ms, 4),
                        "detector": self.detector.name,
                        "batch_size": len(valid),
                    }
                    self.counters["classified"] += 1
                    if label == 1:
                        self.counters["attack_flows"] += 1
                        decisions.append(self._handle_attack(st, now))
                    elif st.classifications == 1:
                        self._emit({
                            "type": "classified", "flow_id": st.key.flow_id,
                            **st.last_result, "features": self.features_for(st),
                            "at": self._clock(),
                        })

        # window finalisation
        for st in list(self.flows.values()):
            reason = self._final_reason(st, now)
            if reason is None:
                continue
            st.final = True
            self._emit({
                "type": "final", "flow_id": st.key.flow_id, "reason": reason,
                "classification": st.last_result,
                "counters": {
                    "fwd_pkts": st.fwd_pkts, "fwd_bytes": st.fwd_bytes,
                    "bwd_pkts": st.bwd_pkts, "bwd_bytes": st.bwd_bytes,
                    "dur_sec": round(st.last_seen - st.first_seen, 3),
                },
                "at": self._clock(),
            })
        return decisions

    def _handle_attack(self, st: FlowState, now: float) -> Decision:
        proba = (st.last_result or {}).get("proba")
        action, detail = self.policy.decide(st.key.flow_id, st.key, proba,
                                            reason=self.detector.name)
        hard_timeout = int(getattr(self.policy, "block_hard_timeout", 0) or 0)
        decision = Decision(
            flow_id=st.key.flow_id, key=st.key, action=action, detail=detail,
            classification=dict(st.last_result or {}), hard_timeout=hard_timeout,
            at=self._clock(),
        )
        if action == "block":
            self.counters["blocked"] += 1
            st.final = True
        elif action == "log_only":
            self.counters["log_only"] += 1
        if action != "none":
            self._emit({
                "type": "decision", "flow_id": st.key.flow_id, "action": action,
                "detail": detail, "classification": st.last_result,
                "features": self.features_for(st), "at": self._clock(),
            })
        elif st.classifications <= 1:
            self._emit({
                "type": "skipped", "flow_id": st.key.flow_id, "detail": detail,
                "classification": st.last_result, "at": self._clock(),
            })
        return decision

    def note_blocked_stats(self, flow_id: str, dropped_pkts: int) -> None:
        """Switch-reported counters of an installed drop rule (evidence)."""
        self.blocked_rules[flow_id] = dropped_pkts

    def summary(self) -> dict[str, Any]:
        return {**self.counters, "active_flows": len(self.flows)}
