"""Traffic helpers for the Mininet testbed (pure stdlib, host-side).

All senders are rate-controlled with wall-clock pacing so that the pps/bps
figures reported in the experiment summary are honest measurements of what
was actually put on the wire (socket errors are counted, not hidden).
"""
from __future__ import annotations

import socket
import time
from typing import Any


def udp_send(
    dst_ip: str,
    dst_port: int,
    pps: float,
    payload_bytes: int,
    duration_sec: float,
    src_port: int = 0,
) -> dict[str, Any]:
    """Send a paced UDP stream. Returns counters for the experiment summary."""
    if pps <= 0 or duration_sec <= 0:
        raise ValueError("pps and duration_sec must be positive")
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    if src_port:
        sock.bind(("", src_port))
    payload = bytes(payload_bytes)
    target = (dst_ip, dst_port)
    interval = 1.0 / float(pps)
    sent = errors = 0
    t0 = time.monotonic()
    deadline = t0 + float(duration_sec)
    next_send = t0
    while time.monotonic() < deadline:
        try:
            sock.sendto(payload, target)
            sent += 1
        except OSError:
            errors += 1
        next_send += interval
        delay = next_send - time.monotonic()
        if delay > 0:
            time.sleep(delay)
    sock.close()
    elapsed = time.monotonic() - t0
    return {
        "target": f"{dst_ip}:{dst_port}",
        "requested_pps": float(pps),
        "payload_bytes": int(payload_bytes),
        "sent": sent,
        "errors": errors,
        "elapsed_sec": round(elapsed, 3),
        "achieved_pps": round(sent / elapsed, 1) if elapsed > 0 else 0.0,
        "achieved_bps": round(sent * payload_bytes * 8 / elapsed, 1) if elapsed > 0 else 0.0,
    }


def ping_command(dst_ip: str, count: int, interval_sec: float) -> str:
    """Shell command for a paced ICMP flow (run inside a Mininet host)."""
    return f"ping -c {int(count)} -i {float(interval_sec)} {dst_ip}"


# Convenient python one-liner template for host-side senders (no extra files).
UDP_SENDER_TEMPLATE = (
    "python3 -c \"from src.sdn.traffic import udp_send; "
    "print(udp_send({dst_ip!r}, {dst_port}, {pps}, {payload_bytes}, {duration_sec}))\""
)


def udp_send_command(
    dst_ip: str,
    dst_port: int,
    pps: float,
    payload_bytes: int,
    duration_sec: float,
) -> str:
    """Host command equivalent of :func:`udp_send` (for `host.popen`)."""
    return UDP_SENDER_TEMPLATE.format(
        dst_ip=dst_ip, dst_port=dst_port, pps=pps,
        payload_bytes=payload_bytes, duration_sec=duration_sec,
    )
