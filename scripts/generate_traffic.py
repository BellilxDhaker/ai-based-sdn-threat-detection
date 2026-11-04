#!/usr/bin/env python3
"""Send paced UDP traffic (normal profile by default) from a Mininet host.

    python scripts/generate_traffic.py --dst 10.0.0.2 --pps 200 --bytes 512 --duration 30
"""
import argparse
import json
import pathlib
import sys

ROOT = str(pathlib.Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.config import load_config
from src.sdn.traffic import udp_send


def main() -> int:
    cfg = load_config("sdn")["traffic"]["normal"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dst", default="10.0.0.2")
    parser.add_argument("--port", type=int, default=9000)
    parser.add_argument("--pps", type=float, default=cfg["udp_pps"])
    parser.add_argument("--bytes", type=int, default=cfg["udp_payload_bytes"])
    parser.add_argument("--duration", type=float, default=cfg["duration_sec"])
    args = parser.parse_args()
    result = udp_send(args.dst, args.port, args.pps, args.bytes, args.duration)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
