"""Machine-local storage roots with explicit durability semantics.

The repository defaults suit a persistent workstation.  HPC launchers override
the roots so large reproducible material lives in scratch while unique run
artifacts remain in backed-up home storage.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _root(environment: str, fallback: Path) -> Path:
    value = os.environ.get(environment)
    return Path(value).expanduser().resolve() if value else fallback.resolve()


def cache_dir() -> Path:
    """Return the wholly disposable cache root."""
    return _root("SSD_RS_CACHE_DIR", PROJECT_ROOT / "cache")


def data_dir() -> Path:
    """Return the bulk source, inventory, and dataset root."""
    return _root("SSD_RS_DATA_DIR", PROJECT_ROOT / "data")


def work_dir() -> Path:
    """Return the disposable build-work root."""
    return _root("SSD_RS_WORK_DIR", PROJECT_ROOT / "work")


def artifacts_root() -> Path:
    """Return the parent whose ``runs/`` directory holds durable run state."""
    return _root("SSD_RS_ARTIFACTS_DIR", PROJECT_ROOT)


def state_dir() -> Path:
    """Return the compact durable provenance and recipe root."""
    return _root("SSD_RS_STATE_DIR", data_dir() / "inventories")


def exports_dir() -> Path:
    """Return the persistent local export root."""
    return _root("SSD_RS_EXPORTS_DIR", PROJECT_ROOT / "exports")
