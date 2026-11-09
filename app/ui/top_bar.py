"""
JARVIS-style command bar: system status, clocks, FPS and action buttons.
"""

from __future__ import annotations

from datetime import datetime
from typing import Dict, Optional

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPen
from PyQt6.QtWidgets import QHBoxLayout, QPushButton, QSlider, QWidget

from app.models.brain_state import BrainSnapshot
from app.models.session import SessionRecorder
from app.ui import theme


class StatusReadout(QWidget):
    """Custom-painted status cluster (status lamp, clock, session timer, FPS)."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumWidth(500)
        self.setFixedHeight(40)
        self._snap: Optional[BrainSnapshot] = None
        self._elapsed = 0.0
        self._fps = 0.0
        self._blink = 0.0
        self.screen_label = ""

    def advance(self, dt: float, snap: BrainSnapshot, elapsed: float, fps: float) -> None:
        self._snap, self._elapsed, self._fps = snap, elapsed, fps
        self._blink = (self._blink + dt * 1.5) % 1.0
        self.update()

    def paintEvent(self, _e) -> None:
        if self._snap is None:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        snap = self._snap
        sec = snap.secondary
        lamp = QColor(255, 190, 60) if snap.paused else theme.qcolor(theme.lighten(sec, 0.3))
        alpha = 120 + 135 * (1 - abs(self._blink * 2 - 1))
        p.setPen(Qt.PenStyle.NoPen)
        lamp.setAlpha(int(alpha))
        p.setBrush(lamp)
        p.drawEllipse(QPointF(10, 20), 5, 5)
        p.setFont(theme.mono_font(8.5, QFont.Weight.Bold))
        p.setPen(theme.TEXT)
        status = "SIMULATION PAUSED" if snap.paused else "NEURAL SIMULATION ACTIVE"
        p.drawText(QRectF(22, 4, 230, 16), Qt.AlignmentFlag.AlignLeft, status)
        p.setFont(theme.mono_font(7.5))
        p.setPen(theme.TEXT_DIM)
        p.drawText(QRectF(22, 21, 260, 14), Qt.AlignmentFlag.AlignLeft,
                   f"MODE {snap.target.name.upper():<6} · {self.screen_label}")

        x = 270
        for label, value in (("LOCAL", datetime.now().strftime("%H:%M:%S")),
                             ("SESSION", SessionRecorder.format_elapsed(self._elapsed)),
                             ("RENDER", f"{self._fps:4.0f} FPS")):
            p.setPen(theme.TEXT_FAINT)
            p.setFont(theme.mono_font(6.5, QFont.Weight.Bold))
            p.drawText(QRectF(x, 4, 80, 12), Qt.AlignmentFlag.AlignLeft, label)
            p.setPen(theme.qcolor(theme.lighten(sec, 0.45)))
            p.setFont(theme.mono_font(10, QFont.Weight.Bold))
            p.drawText(QRectF(x, 16, 90, 18), Qt.AlignmentFlag.AlignLeft, value)
            x += 70 if label == "RENDER" else 72
        p.end()


class TopBar(QWidget):
    action = pyqtSignal(str)
    volume_changed = pyqtSignal(float)

    BUTTONS = (
        ("3d", "3D BRAIN", True, "Toggle the OpenGL 3D brain model (D)"),
        ("binaural", "BINAURAL", True, "Binaural beat tones at the wave frequency – use headphones (B)"),
        ("narrate", "NARRATE", True, "Voice narration of each brainwave state (N)"),
        ("vr", "VR MODE", True, "Side-by-side stereoscopic VR view (V)"),
        ("screen", "DISPLAY ▸", False, "Move the window to the next monitor (M)"),
        ("screenshot", "SNAPSHOT", False, "Export a PNG screenshot (S)"),
        ("csv", "EXPORT CSV", False, "Save session data to CSV (C)"),
        ("fullscreen", "FULLSCREEN", True, "Toggle fullscreen (F / Esc)"),
    )

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedHeight(52)
        self._accent = (80, 220, 255)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 6, 14, 6)
        lay.setSpacing(6)
        self.status = StatusReadout()
        lay.addWidget(self.status)
        lay.addStretch(1)
        self.buttons: Dict[str, QPushButton] = {}
        for key, text, checkable, tip in self.BUTTONS:
            btn = QPushButton(text)
            btn.setObjectName("HudButton")
            btn.setCheckable(checkable)
            btn.setToolTip(tip)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _checked=False, k=key: self.action.emit(k))
            lay.addWidget(btn)
            self.buttons[key] = btn
            if key == "binaural":
                self.volume = QSlider(Qt.Orientation.Horizontal)
                self.volume.setRange(0, 100)
                self.volume.setValue(25)
                self.volume.setFixedWidth(70)
                self.volume.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                self.volume.setToolTip("Binaural volume")
                self.volume.valueChanged.connect(lambda v: self.volume_changed.emit(v / 100))
                lay.addWidget(self.volume)

    def set_checked(self, key: str, checked: bool) -> None:
        btn = self.buttons.get(key)
        if btn is not None:
            btn.blockSignals(True)
            btn.setChecked(checked)
            btn.blockSignals(False)

    def advance(self, dt: float, snap: BrainSnapshot, elapsed: float, fps: float) -> None:
        self._accent = snap.secondary
        self.status.advance(dt, snap, elapsed, fps)
        self.update()

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        bg = QLinearGradient(0, 0, 0, h)
        bg.setColorAt(0, QColor(10, 18, 36, 200))
        bg.setColorAt(1, QColor(6, 10, 22, 120))
        p.fillRect(self.rect(), bg)
        line = QLinearGradient(0, 0, w, 0)
        line.setColorAt(0.0, theme.qcolor(self._accent, 0))
        line.setColorAt(0.5, theme.qcolor(self._accent, 200))
        line.setColorAt(1.0, theme.qcolor(self._accent, 0))
        p.setPen(QPen(line, 1.2))
        p.drawLine(QPointF(0, h - 1), QPointF(w, h - 1))
        # angled HUD notch
        p.setPen(QPen(theme.qcolor(self._accent, 120), 1))
        p.drawLine(QPointF(w * 0.5 - 60, h - 1), QPointF(w * 0.5 - 50, h - 5))
        p.drawLine(QPointF(w * 0.5 - 50, h - 5), QPointF(w * 0.5 + 50, h - 5))
        p.drawLine(QPointF(w * 0.5 + 50, h - 5), QPointF(w * 0.5 + 60, h - 1))
        p.end()
