"""
Phosphor-style oscilloscope.

Two display modes (click to toggle):

* **Y–T** – a rising-edge triggered sweep whose timebase adapts to show about
  three cycles of the dominant frequency, with CRT persistence trails.
* **X–Y** – a Lissajous/phase-space plot of the signal against a delayed copy
  of itself (delay = quarter period), revealing the rhythm's regularity.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Optional

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import QWidget
from scipy.interpolate import CubicSpline

from app.models.brain_state import BrainSnapshot
from app.ui import theme
from app.ui.widgets import FlexHeight
from app.visualization.fastdraw import draw_polyline


class Oscilloscope(FlexHeight, QWidget):
    TRACE_POINTS = 170
    PERSISTENCE = 5

    def __init__(self, fs: int, parent=None) -> None:
        super().__init__(parent)
        self.fs = fs
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.set_flex_height(140, 96)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Click to switch between Y–T sweep and X–Y phase plot")
        self.xy_mode = False
        self._traces: Deque[np.ndarray] = deque(maxlen=self.PERSISTENCE)
        self._snap: Optional[BrainSnapshot] = None
        self._timebase = 0.3
        self._scale = 40.0
        self._frame = 0
        self._screen: Optional[QPixmap] = None
        self._screen_key = None

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.MouseButton.LeftButton:
            self.xy_mode = not self.xy_mode
            self._traces.clear()

    def advance(self, dt: float, signal: np.ndarray, snap: BrainSnapshot, dominant_hz: float) -> None:
        self._snap = snap
        if dt <= 0:
            self.update()
            return
        self._frame += 1
        freq = max(0.5, dominant_hz if dominant_hz > 0 else snap.peak_hz)
        target_tb = float(np.clip(3.0 / freq, 0.06, 2.5))
        self._timebase += (target_tb - self._timebase) * 0.08
        if self._frame % 2 == 0:  # 30 Hz trace capture is plenty for persistence
            trace = self._capture(signal, freq)
            if trace is not None:
                self._traces.append(trace)
        self.update()

    def _capture(self, signal: np.ndarray, freq: float) -> Optional[np.ndarray]:
        n = int(self._timebase * self.fs)
        if len(signal) < n * 2 + 8 or n < 6:
            return None
        if self.xy_mode:
            delay = max(1, int(self.fs / freq / 4))
            seg = signal[-(n * 2):]
            x, y = seg[:-delay], seg[delay:]
            peak = max(5.0, float(np.max(np.abs(seg))))
            self._scale += (peak - self._scale) * 0.1
            t = np.arange(len(x))
            tt = np.linspace(0, len(x) - 1, self.TRACE_POINTS * 2)
            return np.column_stack([CubicSpline(t, x)(tt), CubicSpline(t, y)(tt)]) / self._scale

        # Rising zero-crossing trigger in the older half of the buffer for a stable sweep.
        search = signal[-(n * 2):-n]
        mean = signal[-(n * 3):].mean()
        crossings = np.where((search[:-1] < mean) & (search[1:] >= mean))[0]
        start = len(signal) - n * 2 + (crossings[-1] if len(crossings) else 0)
        seg = signal[start:start + n] - mean
        if len(seg) < 6:
            return None
        peak = max(5.0, float(np.max(np.abs(seg))))
        self._scale += (peak * 1.1 - self._scale) * 0.08
        t = np.arange(len(seg))
        tt = np.linspace(0, len(seg) - 1, self.TRACE_POINTS)
        y = CubicSpline(t, seg)(tt) / self._scale
        return np.column_stack([np.linspace(-1, 1, self.TRACE_POINTS), y])

    @staticmethod
    def _render_screen(p: QPainter, r: QRectF, sec) -> None:
        """Dark screen, 10×8 graticule, centre axes and coloured bezel."""
        p.fillRect(r, QColor(0, 0, 0, 70))
        p.setPen(QPen(QColor(255, 255, 255, 14), 1))
        for i in range(1, 10):
            x = r.left() + r.width() * i / 10
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
        for i in range(1, 8):
            y = r.top() + r.height() * i / 8
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
        p.setPen(QPen(QColor(255, 255, 255, 40), 1))
        p.drawLine(QPointF(r.center().x(), r.top()), QPointF(r.center().x(), r.bottom()))
        p.drawLine(QPointF(r.left(), r.center().y()), QPointF(r.right(), r.center().y()))
        p.setPen(QPen(theme.qcolor(sec, 90), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(r)

    def paintEvent(self, _e) -> None:
        if self._snap is None:
            return
        w, h = self.width(), self.height()
        r = QRectF(6, 6, w - 12, h - 26)
        sec = self._snap.secondary

        # The screen and graticule only change with size and colour: cached.
        dpr = self.devicePixelRatioF()
        key = (w, h, dpr, tuple(int(c) // 3 for c in sec))
        if self._screen is None or self._screen_key != key:
            self._screen = QPixmap(int(w * dpr), int(h * dpr))
            self._screen.setDevicePixelRatio(dpr)
            self._screen.fill(QColor(0, 0, 0, 0))
            sp = QPainter(self._screen)
            sp.setRenderHint(QPainter.RenderHint.Antialiasing)
            self._render_screen(sp, r, sec)
            sp.end()
            self._screen_key = key
        p = QPainter(self)
        p.drawPixmap(0, 0, self._screen)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        cx, cy = r.center().x(), r.center().y()
        sx, sy = r.width() / 2 * 0.96, r.height() / 2 * 0.9
        traces = list(self._traces)
        for k, tr in enumerate(traces):
            age = (k + 1) / len(traces)
            px, py = cx + tr[:, 0] * sx, cy - tr[:, 1] * sy
            if k == len(traces) - 1:
                draw_polyline(p, px, py, QPen(theme.qcolor(sec, 60), 4))
                pen = QPen(theme.qcolor(theme.lighten(sec, 0.55), 250), 1.6)
            else:
                pen = QPen(theme.qcolor(sec, 70 * age ** 2), 1.2)
            draw_polyline(p, px, py, pen)

        p.setFont(theme.mono_font(7.5, QFont.Weight.Bold))
        p.setPen(theme.TEXT_DIM)
        mode = "X–Y PHASE" if self.xy_mode else "Y–T  TRIG ↑"
        tdiv = self._timebase / 10 * 1000
        vdiv = self._scale / 4
        p.drawText(QRectF(8, h - 18, w - 16, 14), Qt.AlignmentFlag.AlignLeft, mode)
        p.drawText(QRectF(8, h - 18, w - 16, 14), Qt.AlignmentFlag.AlignRight,
                   f"{tdiv:5.1f} ms/div   {vdiv:5.1f} µV/div")
        p.end()
