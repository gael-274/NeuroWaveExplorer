"""Filesystem locations used by the application (created on demand)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

APP_NAME = "NeuroWave Explorer"
APP_DIR_NAME = "NeuroWaveExplorer"

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PACKAGE_ROOT / "assets"


def data_root() -> Path:
    root = Path.home() / APP_DIR_NAME
    root.mkdir(parents=True, exist_ok=True)
    return root


def _sub(name: str) -> Path:
    path = data_root() / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def screenshots_dir() -> Path:
    return _sub("screenshots")


def sessions_dir() -> Path:
    return _sub("sessions")


def logs_dir() -> Path:
    return _sub("logs")


def timestamped(directory: Path, prefix: str, suffix: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = directory / f"{prefix}_{stamp}{suffix}"
    counter = 1
    while candidate.exists():
        candidate = directory / f"{prefix}_{stamp}_{counter}{suffix}"
        counter += 1
    return candidate
