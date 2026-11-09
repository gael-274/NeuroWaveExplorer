"""
VR-ready stereoscopic view.

Opens a separate top-level window showing the holographic brain as a
side-by-side (SBS) stereo pair.  Each eye's view uses an opposite
``eye_offset`` so depth layers (aura, cortex, particles, HUD) shift with
parallax, producing a 3D effect in phone-based VR viewers (Google
Cardboard-style), SBS-capable 3D TVs/monitors, or desktop VR mirroring tools.
The window opens fullscreen on a secondary monitor when one is available.
"""

from __future__ import annotations

from PyQt6.QtCore import QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QKeySequence, QPainter, QPen, QShortcut
from PyQt6.QtWidgets import QHBoxLayout, QWidget

from app.models.brain_state import BrainSnapshot
from app.ui import theme
from app.visualization.brain_widget import BrainWidget


class VRWindow(QWidget):
    closed = pyqtSignal()

    EYE_SEPARATION = 14.0

    def __init__(self) -> None:
        super().__init__(None, Qt.WindowType.Window)
        self.setWindowTitle("NeuroWave Explorer — VR Stereo View")
        self.setStyleSheet("background: #000000;")
        self.resize(1280, 640)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.left_eye = BrainWidget(eye_offset=+self.EYE_SEPARATION / 2, seed=21)
        self.right_eye = BrainWidget(eye_offset=-self.EYE_SEPARATION / 2, seed=21)
        lay.addWidget(self.left_eye)
        lay.addWidget(self.right_eye)
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, activated=self.close)

    def set_caption(self, text: str) -> None:
        self.left_eye.caption = text
        self.right_eye.caption = text

    def advance(self, dt: float, snap: BrainSnapshot, fps: float) -> None:
        # Both eyes share the same RNG seed and dt so their particles stay in sync.
        for eye in (self.left_eye, self.right_eye):
            eye.fps = fps
            eye.advance(dt, snap)

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(0, 0, 0))
        p.setPen(QPen(QColor(80, 220, 255, 90), 1))
        x = self.width() / 2
        p.drawLine(int(x), 0, int(x), self.height())
        p.setFont(theme.mono_font(7, QFont.Weight.Bold))
        p.setPen(QColor(130, 152, 186))
        p.drawText(QRectF(0, self.height() - 14, self.width(), 12), Qt.AlignmentFlag.AlignCenter,
                   "SBS STEREO · ESC TO EXIT")
        p.end()

    def closeEvent(self, event) -> None:
        self.closed.emit()
        super().closeEvent(event)
