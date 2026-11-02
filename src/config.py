"""Configuration loading (single entry point for all YAML configs)."""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

_CONFIG_DIR_NAME = "configs"


def repo_root() -> Path:
    """Return the repository root (the closest ancestor containing configs/)."""
    here = Path(__file__).resolve()
    for candidate in here.parents:
        if (candidate / _CONFIG_DIR_NAME).is_dir():
            return candidate
    raise RuntimeError("Repository root not found: no configs/ directory above src/config.py")


def config_path(name: str) -> Path:
    """Absolute path of configs/<name>.yaml."""
    return repo_root() / _CONFIG_DIR_NAME / f"{name}.yaml"


@lru_cache(maxsize=None)
def _parse_config(name: str) -> dict[str, Any]:
    path = config_path(name)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_config(name: str) -> dict[str, Any]:
    """Load configs/<name>.yaml.

    The parse is cached, but every call returns an independent deep copy, so a
    caller mutating its copy can never corrupt later consumers.
    """
    return deepcopy(_parse_config(name))


def resolve_path(relative: str | Path) -> Path:
    """Resolve a repo-relative path from a config value."""
    p = Path(relative)
    return p if p.is_absolute() else repo_root() / p
