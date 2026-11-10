"""
Batched drawing helpers that keep QPainter-heavy widgets inside a 60 FPS budget.

Polylines
    Qt's raster engine strokes one long polyline as a single outline polygon, and
    the cost of filling that polygon grows faster than linearly with the number
    of self-crossings.  A 5-second EEG trace (1 280 steep, zig-zagging points)
    takes 20–90 ms to stroke as a single path, which alone breaks a 60 FPS
    budget.  Stroking the same points as short runs is 5–30× faster.

    Runs are split at the *midpoint* of a segment, which becomes the shared end
    vertex of both runs.  Their flat caps are then perpendicular to the same
    straight line and meet flush, so translucent pens show no overlap specks or
    gaps where runs join.  Dash patterns stay continuous because each run's dash
    offset continues from the arc length before it.

Dots
    Hundreds of small discs drawn one ``drawEllipse`` at a time spend most of
    their time in Python (a colour and a brush per dot).  Quantising them into a
    few size/colour levels and drawing each level with a single round-capped
    ``drawPoints`` call follows the "group drawing by colour" rule.
"""

from __future__ import annotations

from typing import Callable, Tuple

import numpy as np
import pyqtgraph as pg
import pyqtgraph.functions as fn
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QPainter, QPen, QPolygonF

#: Points per run.  Measured best on Qt 6 raster: 16 is ~7× faster than one path,
#: larger runs give back most of the gain.
CHUNK_POINTS = 16


def to_polygon(x: np.ndarray, y: np.ndarray) -> QPolygonF:
    """Build a QPolygonF from coordinate arrays without per-point Python objects."""
    n = min(len(x), len(y))
    poly = fn.create_qpolygonf(n)
    arr = fn.ndarray_from_qpolygonf(poly)
    arr[:, 0] = x[:n]
    arr[:, 1] = y[:n]
    return poly


def _flat_cap_pen(pen: QPen) -> Tuple[QPen, float]:
    """Copy of ``pen`` with flat caps, plus the dash offset that keeps dashes identical.

    Square/round caps lengthen every dash by half a pen width at each end; a
    pattern one width longer per dash, shifted half a width, draws the same dashes.
    """
    pen = QPen(pen)
    shift = 0.0
    if pen.style() != Qt.PenStyle.SolidLine and pen.capStyle() != Qt.PenCapStyle.FlatCap:
        pattern = pen.dashPattern()
        if all(gap >= 1.0 for gap in pattern[1::2]):
            pen.setDashPattern([v + 1.0 if i % 2 == 0 else v - 1.0 for i, v in enumerate(pattern)])
            shift = 0.5
    pen.setCapStyle(Qt.PenCapStyle.FlatCap)
    return pen, shift


def draw_polyline(p: QPainter, x: np.ndarray, y: np.ndarray, pen: QPen,
                  chunk: int = CHUNK_POINTS) -> None:
    """Stroke the polyline through ``(x, y)`` with ``pen`` as short runs (see module docs)."""
    n = min(len(x), len(y))
    if n < 2:
        return
    x, y = np.asarray(x[:n], dtype=float), np.asarray(y[:n], dtype=float)
    pen, shift = _flat_cap_pen(pen)

    # Split segment k → k+1 at its midpoint for k = chunk, 2·chunk, …
    split = np.arange(chunk, n - 1, chunk)
    x = np.insert(x, split + 1, (x[split] + x[split + 1]) / 2)
    y = np.insert(y, split + 1, (y[split] + y[split + 1]) / 2)
    bounds = np.concatenate([[0], split + 1 + np.arange(len(split)), [len(x) - 1]]).tolist()
    poly = to_polygon(x, y)

    dashed = pen.style() != Qt.PenStyle.SolidLine
    if dashed:
        # Dash offsets are measured in pen widths: in pixels for cosmetic pens,
        # in the painter's coordinates otherwise.
        sx, sy = np.diff(x), np.diff(y)
        if pen.isCosmetic():
            t = p.transform()
            sx, sy = sx * t.m11() + sy * t.m21(), sx * t.m12() + sy * t.m22()
        arc = np.concatenate([[0.0], np.cumsum(np.hypot(sx, sy))]) / max(pen.widthF(), 1.0)
        base = pen.dashOffset() + shift

    for start, end in zip(bounds[:-1], bounds[1:]):
        if dashed:
            pen.setDashOffset(base + float(arc[start]))
        p.setPen(pen)
        p.drawPolyline(poly.mid(start, end - start + 1))


def draw_dots(p: QPainter, x: np.ndarray, y: np.ndarray, level: np.ndarray, levels: int,
              style: Callable[[float], Tuple[QColor, float]]) -> None:
    """Draw discs at ``(x, y)`` grouped into ``levels`` buckets of ``level`` (0..1).

    ``style(v)`` returns the colour and radius for a bucket centred on ``v``.
    """
    if len(x) == 0:
        return
    bucket = np.minimum((np.clip(level, 0.0, 1.0) * levels).astype(int), levels - 1)
    pen = QPen()
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    for b in np.unique(bucket):
        sel = bucket == b
        color, radius = style((b + 0.5) / levels)
        if radius <= 0 or color.alpha() == 0:
            continue
        pen.setColor(color)
        pen.setWidthF(2.0 * radius)
        p.setPen(pen)
        p.drawPoints(to_polygon(x[sel], y[sel]))


class ChunkedCurveItem(pg.PlotCurveItem):
    """PlotCurveItem that strokes its line with :func:`draw_polyline`.

    Only the plain line style is supported (no fill, shadow pen or step mode),
    which is all the EEG plot uses.
    """

    def paint(self, p: QPainter, opt, widget) -> None:  # noqa: D401 - Qt API
        x, y = self.getData()
        if x is None or len(x) < 2:
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing, bool(self.opts["antialias"]))
        draw_polyline(p, np.asarray(x, dtype=float), np.asarray(y, dtype=float), self.opts["pen"])
