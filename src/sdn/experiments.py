"""End-to-end experiment runner for the SDN testbed (Ubuntu VM only).

Sequence:
  1. build the Mininet topology and spawn Ryu with explicit env overrides
  2. phase "baseline": normal traffic only (ping + paced UDP, client->server)
  3. phase "attack":   attacker UDP-floods the server
  4. stop everything, split the controller event log per phase, write summary

Everything is timestamped with wall-clock epochs so controller events can be
joined to phases afterwards; no result is hard-coded — the summary is computed
from the events the controller actually emitted.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

from src.config import load_config, repo_root, resolve_path
from src.sdn.traffic import ping_command, udp_send_command

RYU_APP = repo_root() / "src" / "sdn" / "ryu_app.py"


# --------------------------------------------------------------------------- #
def _start_ryu(event_log: Path, detector: str, test_mode: bool,
               mitigation: bool) -> subprocess.Popen:
    env = {
        **os.environ,
        "PYTHONPATH": str(repo_root()),
        "SDN_EVENT_LOG": str(event_log),
        "SDN_DETECTOR": detector,
        "SDN_TEST_MODE": "1" if test_mode else "0",
        "SDN_MITIGATION": "1" if mitigation else "0",
    }
    log_file = (event_log.parent / "ryu_stdout.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(
        ["ryu-manager", "--verbose", str(RYU_APP)],
        cwd=str(repo_root()), env=env,
        stdout=log_file, stderr=subprocess.STDOUT,
    )
    proc._log_file = log_file  # type: ignore[attr-defined]
    return proc


def _stop_proc(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.send_signal(signal.SIGINT)
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    log_file = getattr(proc, "_log_file", None)
    if log_file:
        log_file.close()


def _host_env() -> dict[str, str]:
    return {**os.environ, "PYTHONPATH": str(repo_root())}


# --------------------------------------------------------------------------- #
def _collect_phase(events_path: Path, t0: float, t1: float) -> tuple[list[dict], dict]:
    events: list[dict] = []
    if events_path.exists():
        with events_path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                at = float(ev.get("at", 0))
                if t0 - 0.5 <= at <= t1 + 0.5:
                    events.append(ev)

    decisions = [e for e in events if e.get("type") == "decision"]
    finals = [e for e in events if e.get("type") == "final"]
    errors = [e for e in events if e.get("type") == "error"]
    blocked = [e for e in decisions if e["action"] == "block"]
    log_only = [e for e in decisions if e["action"] == "log_only"]
    attack_flow_ids = {e["flow_id"] for e in decisions}
    normal_finals = [e for e in finals
                     if e.get("classification") and e["classification"].get("label") == 0]
    fp_finals = [e for e in finals
                 if e.get("classification") and e["classification"].get("label") == 1
                 and e["flow_id"] not in attack_flow_ids]

    summary = {
        "events": len(events),
        "classifications": len([e for e in events if e.get("type") == "classified"]),
        "attack_flows": len(attack_flow_ids),
        "blocked": len(blocked),
        "log_only": len(log_only),
        "finalised_flows": len(finals),
        "normal_finals": len(normal_finals),
        "attack_flows_missed": len(fp_finals),
        "errors": len(errors),
        "decisions": [
            {
                "flow_id": e["flow_id"],
                "action": e["action"],
                "detail": e.get("detail"),
                "proba": (e.get("classification") or {}).get("proba"),
                "latency_ms": (e.get("classification") or {}).get("latency_ms"),
                "detector": (e.get("classification") or {}).get("detector"),
                "at": e.get("at"),
            }
            for e in decisions
        ],
    }
    return events, summary


# --------------------------------------------------------------------------- #
def _run_phase(name: str, launch: Callable[[], list[subprocess.Popen]],
               timeout_sec: float) -> dict[str, Any]:
    t0 = time.time()
    procs = launch()
    results = []
    deadline = time.monotonic() + timeout_sec + 5.0
    for proc in procs:
        try:
            out, _ = proc.communicate(timeout=max(1.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            proc.kill()
            out, _ = proc.communicate()
        results.append((proc.args, out))
    t1 = time.time()
    return {"phase": name, "t0": t0, "t1": t1, "hosts": [str(r[0]) for r in results],
            "stdout": [r[1] for r in results]}


# --------------------------------------------------------------------------- #
def run(args: argparse.Namespace) -> dict[str, Any]:
    from src.sdn.topology import build_net

    cfg = load_config("sdn")
    run_id = time.strftime("%Y%m%d-%H%M%S")
    out_dir = resolve_path("reports/experiments") / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    event_log = out_dir / "sdn_events.jsonl"
    if event_log.exists():
        event_log.unlink()

    test_mode = not args.block
    print(f"[run {run_id}] detector={args.detector} test_mode={test_mode}")
    ryu = _start_ryu(event_log, args.detector, test_mode, mitigation=True)
    net = None
    try:
        net = build_net(cfg)
        time.sleep(3.0)                    # switch handshake with the controller
        topo = cfg["topology"]
        normal = cfg["traffic"]["normal"]
        attack = cfg["traffic"]["attack"]
        h1, h2, h3 = (net.get(topo["client"]["name"]),
                      net.get(topo["server"]["name"]),
                      net.get(topo["attacker"]["name"]))

        def baseline() -> list[subprocess.Popen]:
            ping = h1.popen(ping_command(h2.IP(), normal["ping_count"],
                                         normal["ping_interval_sec"]),
                            env=_host_env())
            udp = h1.popen(udp_send_command(h2.IP(), 9000, normal["udp_pps"],
                                            normal["udp_payload_bytes"],
                                            normal["duration_sec"]),
                           env=_host_env())
            return [ping, udp]

        def attack_phase() -> list[subprocess.Popen]:
            return [h3.popen(udp_send_command(h2.IP(), 9000, attack["udp_pps"],
                                              attack["udp_payload_bytes"],
                                              attack["duration_sec"]),
                             env=_host_env())]

        base_timeout = max(normal["duration_sec"], normal["ping_count"] * normal["ping_interval_sec"]) + 2
        base = _run_phase("baseline", baseline, base_timeout)
        time.sleep(3.0)                    # let idle flows finalise before the attack
        atk = _run_phase("attack", attack_phase,
                         float(attack["duration_sec"]) + 2)
        time.sleep(float(cfg["measurement"]["idle_finalize_sec"]) + 2.0)
    finally:
        if net is not None:
            net.stop()
        _stop_proc(ryu)

    base_events, base_summary = _collect_phase(event_log, base["t0"], base["t1"])
    atk_events, atk_summary = _collect_phase(event_log, atk["t0"], atk["t1"])
    shutil.copyfile(event_log, out_dir / "all_events.jsonl")

    summary = {
        "run_id": run_id,
        "detector": args.detector,
        "test_mode": test_mode,
        "phases": {
            "baseline": {**base_summary, "t0": base["t0"], "t1": base["t1"],
                         "host_stdout": base["stdout"]},
            "attack": {**atk_summary, "t0": atk["t0"], "t1": atk["t1"],
                       "host_stdout": atk["stdout"]},
        },
        "config": cfg,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary["phases"][k] for k in ("baseline", "attack")}, indent=2))
    print(f"[run {run_id}] artifacts -> {out_dir}")
    return summary


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the SDN detection/mitigation experiment")
    parser.add_argument("--detector", choices=["model", "threshold"], default="model",
                        help="which scorer the controller uses")
    parser.add_argument("--block", action="store_true",
                        help="install real drop rules (default: TEST MODE, log-only)")
    args = parser.parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":  # pragma: no cover - lab entry point
    sys.exit(main())
