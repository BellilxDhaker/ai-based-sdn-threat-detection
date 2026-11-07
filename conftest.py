"""Pytest bootstrap: make the repository root importable as ``src.*``."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture
def fake_ryu():
    """Install the in-process Ryu stand-in for the duration of a test."""
    from tests import fake_ryu as fr

    fr.install()
    yield fr
    fr.uninstall()
    sys.modules.pop("src.sdn.ryu_app", None)
