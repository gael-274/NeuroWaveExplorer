"""
Logging configuration.

Logs go to a rotating file in ``~/NeuroWaveExplorer/logs`` and to stderr.
:class:`QtLogBridge` additionally forwards records to the UI as Qt signals so
the wave state log can be displayed live inside the application.
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler

from PyQt6.QtCore import QObject, pyqtSignal

from app.utilities.paths import logs_dir

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


class QtLogBridge(QObject, logging.Handler):
    """Logging handler that re-emits formatted records as a Qt signal (thread safe)."""

    message = pyqtSignal(str, int)

    def __init__(self) -> None:
        QObject.__init__(self)
        logging.Handler.__init__(self)
        self.setFormatter(logging.Formatter("%(asctime)s  %(message)s", "%H:%M:%S"))

    def emit(self, record: logging.LogRecord) -> None:  # noqa: D401 - logging API
        try:
            self.message.emit(self.format(record), record.levelno)
        except RuntimeError:
            # The Qt object may already be deleted during interpreter shutdown.
            pass

    def detach(self) -> None:
        """Remove this handler from the root logger and close it.

        Call when the Qt event loop ends.  PyQt deletes the C++ side of QObjects
        during interpreter exit, before ``logging.shutdown`` runs; a handler that
        is still registered then raises ``RuntimeError`` from that atexit hook.
        """
        logging.getLogger().removeHandler(self)
        self.close()


def configure_logging(level: int = logging.INFO) -> QtLogBridge:
    root = logging.getLogger()
    root.setLevel(level)
    for handler in list(root.handlers):
        root.removeHandler(handler)

    formatter = logging.Formatter(_FORMAT)
    file_handler = RotatingFileHandler(logs_dir() / "neurowave.log", maxBytes=1_000_000,
                                       backupCount=3, encoding="utf-8")
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    stream = logging.StreamHandler(sys.stderr)
    stream.setFormatter(formatter)
    root.addHandler(stream)

    bridge = QtLogBridge()
    bridge.setLevel(logging.INFO)
    # Only forward application loggers to the in-app log view.
    bridge.addFilter(lambda rec: rec.name.startswith(("neurowave", "app")))
    root.addHandler(bridge)
    return bridge
