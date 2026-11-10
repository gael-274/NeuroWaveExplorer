"""
Telemetry meters: brain activity gauge, signal strength indicator and the
animated energy field.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Deque, Optional

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QConicalGradient, QFont, QPainter, QPainterPath, QPen, QRadialGradient
from PyQt6.QtWidgets import QWidget

from app.models.brain_state import BrainSnapshot
from app.ui import theme
from app.ui.widgets import FlexHeight
from app.visualization.fastdraw import draw_dots


class ActivityGauge(FlexHeight, QWidget):
    """270° radial gauge showing the simulated brain activity percentage."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMinimumWidth(130)
        self.set_flex_height(120, 84)
        self._value = 0.0
        self._snap: Optional[BrainSnapshot] = None
        self._spin = 0.0

    def advance(self, dt: float, snap: BrainSnapshot) -> None:
        self._snap = snap
        self._value += (snap.activity - self._value) * min(1.0, dt * 4)
        self._spin = (self._spin + dt * 40 * snap.speed) % 360
        self.update()

    def paintEvent(self, _e) -> None:
        if self._snap is None:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        size = min(w, h) - 10
        r = QRectF((w - size) / 2, (h - size) / 2 + 2, size, size)
        prim, sec = self._snap.primary, self._snap.secondary

        p.setPen(QPen(QColor(255, 255, 255, 20), 9, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawArc(r.adjusted(8, 8, -8, -8), 225 * 16, -270 * 16)
        grad = QConicalGradient(r.center(), 225)
        grad.setColorAt(0.0, theme.qcolor(prim))
        grad.setColorAt(0.75, theme.qcolor(theme.lighten(sec, 0.3)))
        grad.setColorAt(1.0, theme.qcolor(prim))
        pen = QPen(grad, 9, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.drawArc(r.adjusted(8, 8, -8, -8), 225 * 16, int(-270 * 16 * self._value / 100))

        # Ticks
        c = r.center()
        rad = size / 2 - 1
        p.setPen(QPen(theme.qcolor(sec, 90), 1))
        for k in range(28):
            ang = math.radians(225 - k * 10)
            r0 = rad - (5 if k % 3 == 0 else 2)
            p.drawLine(QPointF(c.x() + math.cos(ang) * r0, c.y() - math.sin(ang) * r0),
                       QPointF(c.x() + math.cos(ang) * rad, c.y() - math.sin(ang) * rad))
        # Spinning inner dashes
        inner = size / 2 - 24
        pen = QPen(theme.qcolor(sec, 70), 1, Qt.PenStyle.CustomDashLine)
        pen.setDashPattern([3, 5])
        pen.setDashOffset(self._spin / 10)
        p.setPen(pen)
        p.drawEllipse(c, inner, inner)

        p.setPen(theme.TEXT)
        p.setFont(theme.ui_font(17, QFont.Weight.Black))
        p.drawText(QRectF(c.x() - 50, c.y() - 18, 100, 28), Qt.AlignmentFlag.AlignCenter, f"{self._value:.0f}%")
        p.setPen(theme.TEXT_DIM)
        p.setFont(theme.ui_font(6.8, QFont.Weight.Bold))
        p.drawText(QRectF(c.x() - 50, c.y() + 8, 100, 14), Qt.AlignmentFlag.AlignCenter, "BRAIN ACTIVITY")
        p.end()


class SignalStrength(FlexHeight, QWidget):
    """Segmented signal-strength bars with RMS amplitude and SNR readouts."""

    SEGMENTS = 12

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.set_flex_height(64, 46)
        self._level = 0.0
        self._rms = 0.0
        self._snr = 0.0
        self._snap: Optional[BrainSnapshot] = None
        self._history: Deque[float] = deque(maxlen=90)

    def set_measurement(self, rms_uv: float, relative_power: np.ndarray, dominant_index: int) -> None:
        self._rms = rms_uv
        dom = float(relative_power[dominant_index])
        self._snr = 10 * math.log10(max(dom, 1e-4) / max(1 - dom, 1e-4))
        # Map dominance (signal "clarity") to the bar level.
        self._target = float(np.clip(dom * 1.08, 0.05, 1.0))

    def advance(self, dt: float, snap: BrainSnapshot) -> None:
        self._snap = snap
        target = getattr(self, "_target", 0.5)
        self._level += (target - self._level) * min(1.0, dt * 3)
        if dt > 0:
            self._history.append(self._level)
        self.update()

    def paintEvent(self, _e) -> None:
        if self._snap is None:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        sec = self._snap.secondary
        bars_w = min(w * 0.48, 130)
        seg_w = bars_w / self.SEGMENTS
        lit = int(round(self._level * self.SEGMENTS))
        for i in range(self.SEGMENTS):
            bh = (h - 22) * (0.25 + 0.75 * (i + 1) / self.SEGMENTS)
            rect = QRectF(i * seg_w + 1, h - 18 - bh, seg_w - 3, bh)
            on = i < lit
            col = theme.mix(self._snap.primary, theme.lighten(sec, 0.3), i / self.SEGMENTS)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(theme.qcolor(col, 235 if on else 26))
            p.drawRoundedRect(rect, 1.5, 1.5)
        # sparkline
        if len(self._history) > 2:
            x0 = bars_w + 10
            path = QPainterPath()
            hist = list(self._history)
            for k, v in enumerate(hist):
                pt = QPointF(x0 + (w - x0 - 2) * k / (len(hist) - 1), h - 20 - (h - 34) * v)
                path.moveTo(pt) if k == 0 else path.lineTo(pt)
            p.setPen(QPen(theme.qcolor(sec, 170), 1.3))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)
        p.setFont(theme.mono_font(7.5))
        p.setPen(theme.TEXT_DIM)
        p.drawText(QRectF(0, 0, w, 14), Qt.AlignmentFlag.AlignRight, f"RMS {self._rms:5.1f} µV")
        p.drawText(QRectF(0, h - 15, w, 14), Qt.AlignmentFlag.AlignLeft,
                   f"CLARITY {self._level * 100:3.0f}%")
        p.drawText(QRectF(0, h - 15, w, 14), Qt.AlignmentFlag.AlignRight, f"SNR {self._snr:+4.1f} dB")
        p.end()


class EnergyField(FlexHeight, QWidget):
    """Interference-pattern energy field driven by the band mixture."""

    COLS, ROWS = 30, 11
    LEVELS = 12  # dots are drawn in this many size/colour groups

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.set_flex_height(70, 44)
        self._t = 0.0
        self._snap: Optional[BrainSnapshot] = None
        gx, gy = np.meshgrid(np.linspace(0, 1, self.COLS), np.linspace(0, 1, self.ROWS))
        self._gx, self._gy = gx.ravel(), gy.ravel()
        self._sources = np.array([[0.15, 0.5], [0.85, 0.5], [0.5, 0.0], [0.5, 1.0]])

    def advance(self, dt: float, snap: BrainSnapshot) -> None:
        self._snap = snap
        self._t += dt * (0.6 + snap.speed * 1.4)
        self.update()

    def paintEvent(self, _e) -> None:
        if self._snap is None:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        snap = self._snap
        k = 8 + 28 * snap.arousal
        field = np.zeros_like(self._gx)
        for i, (sx, sy) in enumerate(self._sources):
            d = np.hypot((self._gx - sx) * w / h, self._gy - sy)
            field += np.sin(d * k - self._t * (2 + i * 0.7)) * (1 / (1 + d * 2))
        field = (field - field.min()) / (np.ptp(field) + 1e-6)
        prim, light = snap.primary, theme.lighten(snap.secondary, 0.4)
        mx, my = 6, 6
        draw_dots(p, mx + self._gx * (w - 2 * mx), my + self._gy * (h - 2 * my), field, self.LEVELS,
                  lambda v: (theme.qcolor(theme.mix(prim, light, v), 30 + 200 * v ** 1.5), 0.6 + v * 3.2))
        sec = snap.secondary
        glow = QRadialGradient(QPointF(w / 2, h / 2), w / 2)
        glow.setColorAt(0, theme.qcolor(sec, 40 * snap.pulse))
        glow.setColorAt(1, QColor(0, 0, 0, 0))
        p.fillRect(self.rect(), glow)
        p.end()
