"""
Multi-monitor helpers and screenshot export.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

from PyQt6.QtCore import QRect
from PyQt6.QtGui import QGuiApplication, QScreen
from PyQt6.QtWidgets import QWidget

from app.utilities.paths import screenshots_dir, timestamped

log = logging.getLogger("neurowave.screens")


def available_screens() -> List[QScreen]:
    return list(QGuiApplication.screens())


def describe_screen(screen: QScreen) -> str:
    geo = screen.geometry()
    return f"{screen.name() or 'Display'} ({geo.width()}×{geo.height()} @ {screen.refreshRate():.0f} Hz)"


def screen_index_of(widget: QWidget) -> int:
    screens = available_screens()
    current = widget.screen()
    return screens.index(current) if current in screens else 0


def move_to_screen(widget: QWidget, index: int, keep_fullscreen: bool = True) -> Optional[QScreen]:
    """Move a top-level ``widget`` to the screen at ``index`` (wraps around)."""
    screens = available_screens()
    if not screens:
        return None
    screen = screens[index % len(screens)]
    was_full = widget.isFullScreen()
    if was_full:
        widget.showNormal()
    handle = widget.windowHandle()
    if handle is not None:
        handle.setScreen(screen)
    avail: QRect = screen.availableGeometry()
    w = min(widget.width(), avail.width())
    h = min(widget.height(), avail.height())
    widget.resize(w, h)
    widget.move(avail.x() + (avail.width() - w) // 2, avail.y() + (avail.height() - h) // 2)
    if was_full and keep_fullscreen:
        widget.showFullScreen()
    log.info("Window moved to %s", describe_screen(screen))
    return screen


def save_screenshot(widget: QWidget, directory: Optional[Path] = None) -> Path:
    """Grab ``widget`` (including OpenGL children) and save it as PNG."""
    directory = directory or screenshots_dir()
    path = timestamped(directory, "neurowave", ".png")
    pixmap = widget.grab()
    if not pixmap.save(str(path), "PNG"):
        raise OSError(f"Could not write screenshot to {path}")
    log.info("Screenshot saved: %s", path)
    return path
