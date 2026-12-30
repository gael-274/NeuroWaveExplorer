"""
Real-time EEG waveform plot (PyQtGraph).

Displays the last few seconds of the simulated signal as a glowing trace,
overlays the band-pass filtered component of the selected band and shows a
large live frequency readout.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont

from app.models.brain_state import BrainSnapshot
from app.models.brainwave import WAVES
from app.ui import theme
from app.ui.widgets import FlexHeight
from app.visualization.fastdraw import ChunkedCurveItem


class EEGPlot(FlexHeight, pg.PlotWidget):
    WINDOW_SECONDS = 5.0
    RANGE_STEP = 0.03  # re-apply the auto-scaled Y range only after a 3 % change
    BACKGROUND = (7, 12, 26)
    LABEL_GAP_PX = 2  # space between the frequency label and its sub-label

    def __init__(self, fs: int, parent=None) -> None:
        # An opaque background lets Qt skip repainting the translucent widgets
        # beneath the plot whenever PyQtGraph refreshes its scene.
        super().__init__(parent=parent, background=self.BACKGROUND)
        self.viewport().setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.setFrameShape(pg.QtWidgets.QFrame.Shape.NoFrame)
        self.fs = fs
        self.set_flex_height(150, 96)
        self.setMenuEnabled(False)
        self.setMouseEnabled(False, False)
        self.hideButtons()
        item = self.getPlotItem()
        item.showGrid(x=True, y=True, alpha=0.12)
        axis_pen = pg.mkPen(color=(130, 152, 186, 120))
        for name in ("left", "bottom"):
            ax = item.getAxis(name)
            ax.setPen(axis_pen)
            ax.setTextPen(pg.mkPen(color=(130, 152, 186)))
            ax.setStyle(tickFont=theme.mono_font(7.5))
            # The axes also draw the grid across the whole plot, so they repaint with
            # every curve update.  Cache them as pixmaps; pyqtgraph invalidates the
            # cache when the range or size changes.
            ax.setCacheMode(pg.QtWidgets.QGraphicsItem.CacheMode.DeviceCoordinateCache)
        item.setLabel("left", "µV", color="#8298BA")
        item.setLabel("bottom", "time (s)", color="#8298BA")
        n = int(self.WINDOW_SECONDS * fs)
        self._x = np.linspace(-self.WINDOW_SECONDS, 0, n)
        self.setXRange(-self.WINDOW_SECONDS, 0, padding=0)
        # Chunked curves: a single 1 280-point antialiased stroke costs 20–90 ms per frame.
        self._glow = self._add_curve(n, pg.mkPen((0, 229, 255, 60), width=6))
        # Performance mode's glow: one non-antialiased drawLines pass through every second
        # point (~1.5 ms instead of ~3 ms; the crisp trace is drawn on top).  Its colour is
        # pre-blended onto the plot background, so overlapping segment ends cannot stack up
        # into a brighter line.
        self._glow_simple = self._add_curve(n, pg.mkPen((7, 70, 90), width=5), pg.PlotCurveItem)
        self._glow_simple.setSegmentedLineMode("on")
        self._glow_simple.opts["antialias"] = False
        self._glow_simple.setVisible(False)
        self._band = self._add_curve(n, pg.mkPen((255, 255, 255, 90), width=1.2, style=Qt.PenStyle.DashLine))
        # The trace pen is opaque, so pyqtgraph's segment mode (one drawLines call) has no
        # visible overlaps and is cheaper still.
        self._trace = self._add_curve(n, pg.mkPen((0, 229, 255), width=1.6), pg.PlotCurveItem)
        self._trace.setSegmentedLineMode("on")
        self._yr = 60.0
        self._yr_shown = self._yr
        self.setYRange(-self._yr, self._yr, padding=0)

        self._label = pg.TextItem(anchor=(1, 0))
        self._label.setFont(theme.ui_font(20, QFont.Weight.Black))
        self.addItem(self._label, ignoreBounds=True)
        self._sublabel = pg.TextItem(anchor=(1, 0), color=(130, 152, 186))
        self._sublabel.setFont(theme.mono_font(8))
        self.addItem(self._sublabel, ignoreBounds=True)
        # The labels' pixel-to-µV conversion changes when the plot is resized, so re-place
        # them right away rather than waiting for the next frame.
        item.getViewBox().sigResized.connect(self._place_labels)
        self._band_signal = np.zeros(n)
        self.dominant_hz = 0.0

    def _add_curve(self, n: int, pen, kind: type = ChunkedCurveItem) -> pg.PlotCurveItem:
        curve = kind(self._x, np.zeros(n), pen=pen, skipFiniteCheck=True)
        self.addItem(curve)
        return curve

    def set_simple_glow(self, on: bool) -> None:
        """Switch between the full translucent glow and performance mode's single-pass one."""
        self._glow.setVisible(not on)
        self._glow_simple.setVisible(on)

    def set_band_overlay(self, band: np.ndarray) -> None:
        n = len(self._x)
        if len(band) >= n:
            self._band_signal = band[-n:]

    def advance(self, signal: np.ndarray, snap: BrainSnapshot, dominant_hz: float) -> None:
        n = len(self._x)
        y = signal[-n:]
        if len(y) < n:
            y = np.concatenate([np.zeros(n - len(y)), y])
        sec = snap.secondary
        self._trace.setData(self._x, y, pen=pg.mkPen(theme.qcolor(theme.lighten(sec, 0.25)), width=1.6))
        if self._glow_simple.isVisible():
            # 55/255 of the wave colour over the plot background, as one opaque colour.
            glow = tuple(int(b + (c - b) * 55 / 255) for c, b in zip(sec, self.BACKGROUND))
            self._glow_simple.setData(self._x[::2], y[::2], pen=pg.mkPen(glow, width=5))
        else:
            self._glow.setData(self._x, y, pen=pg.mkPen(theme.qcolor(sec, 55), width=6))
        self._band.setData(self._x, self._band_signal,
                           pen=pg.mkPen(theme.qcolor(theme.lighten(snap.primary, 0.6), 110), width=1.1,
                                        style=Qt.PenStyle.DashLine))
        # Smooth auto-scaling
        peak = max(8.0, float(np.percentile(np.abs(y), 99)) * 1.25)
        self._yr += (peak - self._yr) * 0.05
        # A range change makes both axes regenerate their tick pictures, so only
        # apply it once the eased scale has moved by a visible amount.
        if abs(self._yr - self._yr_shown) > self._yr_shown * self.RANGE_STEP:
            self._yr_shown = self._yr
            self.setYRange(-self._yr_shown, self._yr_shown, padding=0)

        target = WAVES[snap.target_index]
        self.dominant_hz += (dominant_hz - self.dominant_hz) * 0.15
        self._label.setText(f"{self.dominant_hz:5.1f} Hz", color=theme.qcolor(theme.lighten(sec, 0.3)))
        self._sublabel.setText(f"{target.symbol} {target.name}  ·  band {target.range_label}  ·  "
                               f"dashed = isolated {target.name.lower()} component")
        self._place_labels()

    def _place_labels(self, *_) -> None:
        """Put the frequency label at the top right and its sub-label directly beneath it."""
        top = self._yr_shown * 0.98
        self._label.setPos(-0.08, top)
        self._sublabel.setPos(-0.08, top - self._label_height_in_data())

    def _label_height_in_data(self) -> float:
        """Height of the big frequency label in Y data units.

        Text items are drawn at a fixed pixel size whatever the axis range, so the
        sub-label offset comes from the label's rendered height (font metrics plus
        the text document's margin) converted through the view's pixels-per-µV.
        """
        px = self._label.textItem.boundingRect().height() + self.LABEL_GAP_PX
        vb = self.getPlotItem().getViewBox()
        lo, hi = vb.viewRange()[1]
        height = vb.height()
        if height <= 0:  # not laid out yet; the next frame corrects it
            return (hi - lo) * 0.18
        return px * (hi - lo) / height
