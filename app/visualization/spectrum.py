"""
Frequency spectrum analyser with a logarithmic frequency axis.

The Welch PSD is aggregated into log-spaced bins between 0.5 and 100 Hz and
drawn as glowing bars coloured by brainwave band, with falling peak-hold caps,
a dB grid and band labels.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import QWidget

from app.models.analysis import SpectrumResult
from app.models.brain_state import BrainSnapshot
from app.models.brainwave import WAVES
from app.ui import theme
from app.ui.widgets import FlexHeight


class SpectrumAnalyzer(FlexHeight, QWidget):
    N_BINS = 56
    F_MIN, F_MAX = 0.5, 100.0
    DB_MIN, DB_MAX = -25.0, 35.0

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.set_flex_height(140, 96)
        self._edges = np.geomspace(self.F_MIN, self.F_MAX, self.N_BINS + 1)
        self._centers = np.sqrt(self._edges[:-1] * self._edges[1:])
        self._band_of_bin = np.array([self._band_index(f) for f in self._centers])
        self._level = np.zeros(self.N_BINS)
        self._target = np.zeros(self.N_BINS)
        self._peak = np.zeros(self.N_BINS)
        self._snap: Optional[BrainSnapshot] = None
        self.dominant_hz = 0.0
        self._grid: Optional[QPixmap] = None  # dB grid, band regions and labels
        self._grid_key = None

    @staticmethod
    def _band_index(freq: float) -> int:
        for w in WAVES:
            if w.low_hz <= freq < w.high_hz:
                return w.index
        return len(WAVES) - 1

    def set_spectrum(self, res: SpectrumResult) -> None:
        if res.freqs.size < 4:
            return
        f, psd = res.freqs, res.psd
        vals = np.empty(self.N_BINS)
        for i in range(self.N_BINS):
            lo, hi = self._edges[i], self._edges[i + 1]
            mask = (f >= lo) & (f < hi)
            if mask.any():
                vals[i] = psd[mask].mean()
            else:  # narrow low-frequency bins: interpolate
                vals[i] = np.interp(self._centers[i], f, psd)
        db = 10 * np.log10(vals + 1e-6)
        self._target = np.clip((db - self.DB_MIN) / (self.DB_MAX - self.DB_MIN), 0, 1)
        self.dominant_hz = res.dominant_hz

    def advance(self, dt: float, snap: BrainSnapshot) -> None:
        self._snap = snap
        if dt > 0:
            rise = self._target > self._level
            k_up, k_down = min(1.0, dt * 18), min(1.0, dt * 5)
            self._level += (self._target - self._level) * np.where(rise, k_up, k_down)
            self._peak = np.maximum(self._peak - dt * 0.25, self._level)
        self.update()

    def _x_of(self, freq: float, left: float, width: float) -> float:
        return left + width * (math.log(freq / self.F_MIN) / math.log(self.F_MAX / self.F_MIN))

    LEFT, RIGHT, TOP, BOTTOM = 34, 8, 6, 30

    def paintEvent(self, _e) -> None:
        if self._snap is None:
            return
        w, h = self.width(), self.height()

        # Grid, band regions and text only change with size and the band mix
        # (i.e. during transitions), so they are cached as one pixmap.
        dpr = self.devicePixelRatioF()
        weights = tuple(round(float(x), 2) for x in self._snap.weights)
        key = (w, h, dpr, weights)
        if self._grid is None or self._grid_key != key:
            self._grid = QPixmap(int(w * dpr), int(h * dpr))
            self._grid.setDevicePixelRatio(dpr)
            self._grid.fill(QColor(0, 0, 0, 0))
            gp = QPainter(self._grid)
            gp.setRenderHint(QPainter.RenderHint.Antialiasing)
            self._render_grid(gp, w, h, weights)
            gp.end()
            self._grid_key = key
        p = QPainter(self)
        p.drawPixmap(0, 0, self._grid)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._paint_bars(p, w, h)
        p.end()

    def _render_grid(self, p: QPainter, w: int, h: int, weights) -> None:
        left, right, top, bottom = self.LEFT, self.RIGHT, self.TOP, self.BOTTOM
        pw, ph = w - left - right, h - top - bottom

        # dB grid
        p.setFont(theme.mono_font(7))
        for db in range(-20, int(self.DB_MAX) + 1, 10):
            y = top + ph * (1 - (db - self.DB_MIN) / (self.DB_MAX - self.DB_MIN))
            p.setPen(QPen(QColor(255, 255, 255, 16), 1))
            p.drawLine(QPointF(left, y), QPointF(left + pw, y))
            p.setPen(theme.TEXT_FAINT)
            p.drawText(QRectF(0, y - 7, left - 4, 14), Qt.AlignmentFlag.AlignRight, f"{db:+d}")

        # Band regions
        for wv in WAVES:
            x0 = self._x_of(max(wv.low_hz, self.F_MIN), left, pw)
            x1 = self._x_of(min(wv.high_hz, self.F_MAX), left, pw)
            active = weights[wv.index]
            p.fillRect(QRectF(x0, top, x1 - x0, ph), theme.qcolor(wv.primary_rgb, 10 + 40 * active))
            p.setPen(QPen(QColor(255, 255, 255, 25), 1, Qt.PenStyle.DotLine))
            p.drawLine(QPointF(x0, top), QPointF(x0, top + ph))
            p.setPen(theme.qcolor(theme.lighten(wv.secondary_rgb, 0.3), 120 + 135 * active))
            p.setFont(theme.ui_font(8.5, QFont.Weight.Bold))
            p.drawText(QRectF(x0, h - bottom + 2, x1 - x0, 14), Qt.AlignmentFlag.AlignCenter,
                       f"{wv.symbol} {wv.name}")

        # Frequency ticks
        p.setFont(theme.mono_font(6.5))
        p.setPen(theme.TEXT_FAINT)
        for f in (1, 2, 4, 8, 12, 20, 30, 50, 100):
            x = self._x_of(f, left, pw)
            p.drawText(QRectF(x - 14, h - 14, 28, 12), Qt.AlignmentFlag.AlignCenter, f"{f}")

    def _paint_bars(self, p: QPainter, w: int, h: int) -> None:
        left, right, top, bottom = self.LEFT, self.RIGHT, self.TOP, self.BOTTOM
        pw, ph = w - left - right, h - top - bottom

        # Bars
        bar_w = pw / self.N_BINS
        p.setPen(Qt.PenStyle.NoPen)
        for i in range(self.N_BINS):
            wv = WAVES[self._band_of_bin[i]]
            x = left + i * bar_w
            level = self._level[i]
            bh = ph * level
            rect = QRectF(x + 1, top + ph - bh, bar_w - 2, bh)
            g = QLinearGradient(rect.bottomLeft(), rect.topLeft())
            g.setColorAt(0, theme.qcolor(wv.primary_rgb, 150))
            g.setColorAt(1, theme.qcolor(theme.lighten(wv.secondary_rgb, 0.3), 245))
            p.setBrush(g)
            p.drawRoundedRect(rect, 1.5, 1.5)
            py = top + ph * (1 - self._peak[i])
            p.fillRect(QRectF(x + 1, py - 1.5, bar_w - 2, 2), theme.qcolor(theme.lighten(wv.secondary_rgb, 0.6), 230))

        # Dominant frequency marker
        if self.dominant_hz > 0:
            x = self._x_of(min(max(self.dominant_hz, self.F_MIN), self.F_MAX), left, pw)
            p.setPen(QPen(QColor(255, 255, 255, 160), 1, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(x, top), QPointF(x, top + ph))
            p.setFont(theme.mono_font(7.5, QFont.Weight.Bold))
            p.setPen(QColor(255, 255, 255, 220))
            p.drawText(QRectF(x + 4, top, 90, 14), Qt.AlignmentFlag.AlignLeft, f"peak {self.dominant_hz:.1f} Hz")
