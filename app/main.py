"""
NeuroWave Explorer – Brainwave Visualization Simulator.

Entry point.  Run either of:

    python -m app.main            (from the project root)
    python app/main.py

Command-line options:

    --fps N        target frame rate (default 60)
    --screen N     open on monitor N (1-based)
    --fullscreen   start in fullscreen
    --no-audio     disable the binaural audio engine
    --opengl       let PyQtGraph plots render through OpenGL
    --debug        verbose logging

IMPORTANT: this application does NOT read brain signals. Keyboard input
selects simulated brainwave states for education and visualisation.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

# Allow ``python app/main.py`` as well as ``python -m app.main``.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NeuroWave Explorer – brainwave visualization simulator")
    parser.add_argument("--fps", type=int, default=60, help="target frame rate (default: 60)")
    parser.add_argument("--screen", type=int, default=0, help="monitor to open on (1-based)")
    parser.add_argument("--fullscreen", action="store_true", help="start fullscreen")
    parser.add_argument("--no-audio", action="store_true", help="disable binaural audio")
    parser.add_argument("--opengl", action="store_true", help="GPU-accelerate PyQtGraph plots via OpenGL")
    parser.add_argument("--debug", action="store_true", help="verbose logging")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)

    # High-DPI friendly rendering and smooth (non-rounded) scale factors.
    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")

    import pyqtgraph as pg
    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QGuiApplication, QSurfaceFormat
    from PyQt6.QtWidgets import QApplication

    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    fmt = QSurfaceFormat()
    fmt.setSamples(4)            # MSAA for the OpenGL brain
    fmt.setSwapInterval(1)       # v-sync → tear-free 60 FPS
    QSurfaceFormat.setDefaultFormat(fmt)

    pg.setConfigOptions(antialias=True, useOpenGL=args.opengl, foreground="#8298BA")

    app = QApplication(sys.argv)
    app.setApplicationName("NeuroWave Explorer")
    app.setOrganizationName("NeuroWave")
    app.setApplicationDisplayName("NeuroWave Explorer")

    from app.ui import theme
    from app.ui.main_window import MainWindow
    from app.utilities import screens
    from app.utilities.logger import configure_logging

    bridge = configure_logging(logging.DEBUG if args.debug else logging.INFO)
    app.setStyleSheet(theme.STYLESHEET)
    app.setFont(theme.ui_font(10))

    window = MainWindow(log_bridge=bridge, target_fps=max(15, min(240, args.fps)),
                        enable_audio=not args.no_audio)
    window.show()
    if args.screen > 0:
        screens.move_to_screen(window, args.screen - 1)
    if args.fullscreen:
        window.toggle_fullscreen()
    try:
        return app.exec()
    finally:
        bridge.detach()


if __name__ == "__main__":
    # Model training runs in a spawned process; this keeps that working in frozen builds.
    import multiprocessing
    multiprocessing.freeze_support()
    sys.exit(main())
