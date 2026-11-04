#!/usr/bin/env python3
"""Entry point: run the SDN experiment (Ubuntu VM with Mininet + Ryu).

    python scripts/run_experiments.py --detector model           # AI, log-only
    python scripts/run_experiments.py --detector threshold       # baseline
    python scripts/run_experiments.py --detector model --block   # real drops
"""
import pathlib
import sys

ROOT = str(pathlib.Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.sdn.experiments import main

if __name__ == "__main__":
    sys.exit(main())
