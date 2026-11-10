"""
Holographic 3D-style brain with a JARVIS-inspired HUD.

The brain is drawn in a sagittal (side) view from procedurally generated
geometry: a cerebrum outline built from cubic Béziers, gyri produced by
smooth random walks clipped to the cortex, a foliated cerebellum and the
brain stem.  Volumetric shading (radial gradients, rim light, specular
highlight) gives a semi-transparent 3D look, and the whole model:

* morphs colour with the current wave mixture,
* pulses at the (perceptual) wave pulse frequency,
* lights up neural activation hot-spots,
* emits particle streams from the cortical surface,
* crackles with electric arcs in high-frequency states.

Rotating segmented rings, tick scales and telemetry readouts surround the
brain to form the "neural core" HUD.  An optional ``eye_offset`` applies
parallax between depth layers so two instances form a stereoscopic pair for
the VR mode.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np
from PyQt6.QtCore import QLineF, QPointF, QRectF, Qt
from PyQt6.QtGui import (QBrush, QColor, QFont, QPainter, QPainterPath, QPen, QPixmap, QRadialGradient,
                         QTransform, QLinearGradient)
from PyQt6.QtWidgets import QWidget

from app.models.brain_state import BrainSnapshot
from app.models.brainwave import WAVES
from app.ui import theme
from app.ui.widgets import FlexHeight
from app.visualization.fastdraw import draw_dots


def _build_cerebrum() -> QPainterPath:
    """Cerebrum outline in normalised coordinates (x: back -1 → front +1)."""
    path = QPainterPath(QPointF(0.95, 0.15))
    path.cubicTo(QPointF(1.03, -0.25), QPointF(0.78, -0.64), QPointF(0.25, -0.69))
    path.cubicTo(QPointF(-0.25, -0.75), QPointF(-0.82, -0.56), QPointF(-0.96, -0.14))
    path.cubicTo(QPointF(-1.05, 0.12), QPointF(-0.92, 0.32), QPointF(-0.66, 0.31))
    path.cubicTo(QPointF(-0.42, 0.31), QPointF(-0.22, 0.24), QPointF(-0.02, 0.28))
    path.cubicTo(QPointF(0.18, 0.50), QPointF(0.55, 0.50), QPointF(0.66, 0.30))
    path.cubicTo(QPointF(0.76, 0.18), QPointF(0.86, 0.25), QPointF(0.95, 0.15))
    path.closeSubpath()
    return path


def _build_cerebellum() -> QPainterPath:
    path = QPainterPath()
    path.addEllipse(QPointF(-0.6, 0.43), 0.31, 0.17)
    return path


def _build_stem() -> QPainterPath:
    path = QPainterPath(QPointF(-0.30, 0.26))
    path.cubicTo(QPointF(-0.30, 0.50), QPointF(-0.36, 0.70), QPointF(-0.38, 0.88))
    path.lineTo(QPointF(-0.22, 0.88))
    path.cubicTo(QPointF(-0.20, 0.70), QPointF(-0.14, 0.50), QPointF(-0.10, 0.28))
    path.closeSubpath()
    return path


def _build_gyri(cerebrum: QPainterPath, rng: np.random.Generator, count: int = 120) -> QPainterPath:
    """Cortical folds as streamlines of a smooth direction field.

    Neighbouring streamlines run roughly parallel and meander together, which
    reads much more like real gyri and sulci than independent random walks.
    """
    path = QPainterPath()
    bounds = cerebrum.boundingRect()
    ph = rng.uniform(0, 2 * math.pi, 3)

    def field(x: float, y: float) -> float:
        return (1.5 * math.sin(3.1 * x + ph[0]) + 1.1 * math.cos(4.3 * y + ph[1])
                + 0.8 * math.sin(2.4 * (x + y) + ph[2]))

    made = attempts = 0
    while made < count and attempts < count * 30:
        attempts += 1
        x = rng.uniform(bounds.left(), bounds.right())
        y = rng.uniform(bounds.top(), bounds.bottom())
        if not cerebrum.contains(QPointF(x, y)):
            continue
        steps = int(rng.integers(12, 26))
        wiggle_phase = rng.uniform(0, 2 * math.pi)
        prev = QPointF(x, y)
        path.moveTo(prev)
        for k in range(steps):
            ang = field(prev.x(), prev.y()) + 0.55 * math.sin(k * 1.25 + wiggle_phase)
            nxt = QPointF(prev.x() + math.cos(ang) * 0.034, prev.y() + math.sin(ang) * 0.034)
            if not cerebrum.contains(nxt):
                break
            mid = QPointF((prev.x() + nxt.x()) / 2 + math.cos(ang + 1.57) * 0.006,
                          (prev.y() + nxt.y()) / 2 + math.sin(ang + 1.57) * 0.006)
            path.quadTo(mid, nxt)
            prev = nxt
        made += 1
    # Major landmarks: central sulcus and lateral (Sylvian) fissure.
    path.moveTo(QPointF(0.12, -0.70))
    path.cubicTo(QPointF(0.05, -0.45), QPointF(0.18, -0.25), QPointF(0.06, -0.02))
    path.moveTo(QPointF(-0.05, 0.22))
    path.cubicTo(QPointF(0.15, 0.08), QPointF(0.40, 0.05), QPointF(0.62, 0.10))
    return path


def _build_folia() -> QPainterPath:
    path = QPainterPath()
    for k in range(7):
        y = 0.30 + k * 0.035
        path.moveTo(QPointF(-0.88, y + 0.02))
        path.cubicTo(QPointF(-0.75, y - 0.02), QPointF(-0.45, y - 0.02), QPointF(-0.32, y + 0.03))
    return path


class BrainWidget(FlexHeight, QWidget):
    """Central animated brain + HUD rings."""

    MAX_PARTICLES = 320

    def __init__(self, parent=None, eye_offset: float = 0.0, show_hud: bool = True, seed: int = 11) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMinimumWidth(260)
        self.set_flex_height(260, 170)
        self.eye_offset = eye_offset
        self.show_hud = show_hud
        self._rng = np.random.default_rng(seed)
        self._cerebrum = _build_cerebrum()
        self._cerebellum = _build_cerebellum()
        self._stem = _build_stem()
        self._gyri = _build_gyri(self._cerebrum, np.random.default_rng(seed))
        self._folia = _build_folia()
        self._outline_pts = self._sample_outline()
        self._inside_pts = self._sample_inside(260)
        self._snap: Optional[BrainSnapshot] = None
        self._t = 0.0
        self._ring_angle = 0.0
        # particles: x, y, vx, vy, life, max_life (normalised brain coordinates)
        self._particles = np.zeros((0, 6))
        self._activations: List[list] = []  # [x, y, life, max_life, size]
        self._arcs: List[list] = []         # [points ndarray, life]
        self._emit_acc = 0.0
        self._detail_cache: Optional[QPixmap] = None
        self._detail_key = None
        self._detail_rect = self._cerebrum.boundingRect().adjusted(-0.03, -0.03, 0.03, 0.03)
        self._layers: dict = {}  # name -> (key, rect, pixmap): palette-only layers, see _layer()
        self.quality = 1.0  # 0.35..1, lowered automatically on slow machines
        self.caption = ""
        self.fps = 0.0
        self.measured_hz = 0.0

    # ------------------------------------------------------------------ geometry helpers
    def _sample_outline(self, n: int = 180) -> np.ndarray:
        pts = []
        for i in range(n):
            pt = self._cerebrum.pointAtPercent(i / n)
            pts.append((pt.x(), pt.y()))
        return np.array(pts)

    def _sample_inside(self, n: int) -> np.ndarray:
        bounds = self._cerebrum.boundingRect()
        pts = []
        while len(pts) < n:
            x = self._rng.uniform(bounds.left(), bounds.right())
            y = self._rng.uniform(bounds.top(), bounds.bottom())
            if self._cerebrum.contains(QPointF(x, y)):
                pts.append((x, y))
        return np.array(pts)

    def reset(self) -> None:
        self._particles = np.zeros((0, 6))
        self._activations.clear()
        self._arcs.clear()

    # ------------------------------------------------------------------ animation
    def advance(self, dt: float, snap: BrainSnapshot) -> None:
        self._snap = snap
        if dt > 0:
            self._t += dt
            speed = snap.speed
            self._ring_angle = (self._ring_angle + dt * (8 + 22 * speed)) % 360
            self._update_particles(dt, snap)
            self._update_activations(dt, snap)
        self.update()

    def _update_particles(self, dt: float, snap: BrainSnapshot) -> None:
        rng = self._rng
        rate = (18 + 150 * snap.particle_density * (0.4 + snap.arousal)) * self.quality
        self._emit_acc += rate * dt
        n_new = int(self._emit_acc)
        self._emit_acc -= n_new
        if n_new:
            idx = rng.integers(0, len(self._outline_pts), n_new)
            base = self._outline_pts[idx]
            normal = base / (np.linalg.norm(base, axis=1, keepdims=True) + 1e-6)
            spd = (0.05 + 0.22 * snap.speed) * rng.uniform(0.5, 1.3, (n_new, 1))
            vel = normal * spd + rng.normal(0, 0.03, (n_new, 2))
            life = rng.uniform(0.9, 2.4, n_new) / (0.6 + snap.speed * 0.4)
            new = np.column_stack([base, vel, life, life])
            limit = int(self.MAX_PARTICLES * self.quality)
            self._particles = np.vstack([self._particles, new])[-limit:]
        if len(self._particles):
            p = self._particles
            # Swirl: rotate velocity slightly – theta streams curve more.
            swirl = 0.6 * snap.weights[1] + 0.25
            c, s = math.cos(swirl * dt), math.sin(swirl * dt)
            vx, vy = p[:, 2].copy(), p[:, 3].copy()
            p[:, 2] = vx * c - vy * s
            p[:, 3] = vx * s + vy * c
            p[:, 0] += p[:, 2] * dt
            p[:, 1] += p[:, 3] * dt
            p[:, 4] -= dt
            self._particles = p[p[:, 4] > 0]

    def _update_activations(self, dt: float, snap: BrainSnapshot) -> None:
        rng = self._rng
        rate = 2 + 40 * snap.arousal ** 1.3
        for _ in range(rng.poisson(rate * dt)):
            x, y = self._inside_pts[rng.integers(0, len(self._inside_pts))]
            life = rng.uniform(0.25, 0.9) / (0.5 + snap.speed * 0.5)
            self._activations.append([x, y, life, life, rng.uniform(0.6, 1.4)])
        for a in self._activations:
            a[2] -= dt
        self._activations = [a for a in self._activations if a[2] > 0][-90:]

        # Electric arcs between activation sites – strongest in gamma.
        gamma = snap.weights[4] + 0.4 * snap.weights[3]
        if rng.random() < gamma * dt * 9 and len(self._activations) >= 2:
            a, b = rng.choice(len(self._activations), 2, replace=False)
            p0 = np.array(self._activations[a][:2])
            p1 = np.array(self._activations[b][:2])
            segs = 9
            t = np.linspace(0, 1, segs)[:, None]
            pts = p0 + (p1 - p0) * t
            perp = np.array([-(p1 - p0)[1], (p1 - p0)[0]])
            jitter = rng.normal(0, 0.06, (segs, 1)) * perp
            jitter[0] = jitter[-1] = 0
            self._arcs.append([pts + jitter, 0.18])
        for arc in self._arcs:
            arc[1] -= dt
        self._arcs = [a for a in self._arcs if a[1] > 0]

    # ------------------------------------------------------------------ painting
    def paintEvent(self, _event) -> None:
        snap = self._snap
        if snap is None:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        prim, sec = snap.primary, snap.secondary
        cx, cy = w / 2, h / 2
        radius = min(w, h) * 0.46

        if self.show_hud:
            self._paint_hud(p, cx - self.eye_offset * 0.5, cy, radius, snap)

        # Brain transform (normalised → pixels), with pulsing scale.
        pulse = snap.pulse
        scale = radius * 0.78 * (1 + 0.022 * (pulse - 0.5) * (0.6 + snap.glow))
        brain_cx = cx + self.eye_offset
        xf = QTransform()
        xf.translate(brain_cx, cy - radius * 0.06)
        xf.scale(scale, scale)

        # Outer aura
        aura = QRadialGradient(QPointF(brain_cx, cy), radius * 1.05)
        aura.setColorAt(0.0, theme.qcolor(sec, 70 + 70 * snap.glow * pulse))
        aura.setColorAt(0.45, theme.qcolor(prim, 30 + 30 * pulse))
        aura.setColorAt(1.0, theme.qcolor(prim, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(aura)
        p.drawEllipse(QPointF(brain_cx, cy), radius * 1.05, radius * 1.05)

        p.save()
        p.setTransform(xf)
        self._paint_brain_body(p, snap, scale, radius * 0.78)
        p.restore()

        self._paint_particles(p, xf, snap)
        if self.show_hud:
            self._paint_readouts(p, w, h, snap)
        if self.caption:
            self._paint_caption(p, w, h, sec)
        p.end()

    def _detail_pixmap(self, scale: float) -> QPixmap:
        """Cortical folds rendered once per size (white ridges, dark grooves) and cached.

        Stroking ~60 curved paths every frame is the most expensive operation in the
        scene; caching them as a neutral-coloured layer that is composited over the
        (continuously recoloured) cortex keeps the brain at 60 FPS.
        """
        dpr = self.devicePixelRatioF()
        key = (int(scale), dpr)
        if self._detail_cache is not None and self._detail_key == key:
            return self._detail_cache
        b = self._detail_rect
        pm = QPixmap(int(b.width() * scale * dpr) + 2, int(b.height() * scale * dpr) + 2)
        pm.setDevicePixelRatio(dpr)
        pm.fill(QColor(0, 0, 0, 0))
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.scale(scale, scale)
        p.translate(-b.left(), -b.top())
        p.setClipPath(self._cerebrum)
        px = 1.0 / scale
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(0, 0, 10, 130), 4.2 * px, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawPath(self._gyri)
        p.translate(-0.006, -0.006)
        p.setPen(QPen(QColor(255, 255, 255, 190), 1.4 * px, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawPath(self._gyri)
        p.end()
        self._detail_cache, self._detail_key = pm, key
        return pm

    def _layer(self, name: str, base_scale: float, colors: tuple, margin_px: float,
               bounds: QRectF, render) -> Tuple[QRectF, QPixmap]:
        """A layer that depends only on the palette, rendered once and cached as a pixmap.

        ``render(painter, px)`` draws in normalised brain coordinates (``px`` is one
        pixel).  The cache is keyed on size and on colours quantised like
        ``NeuralBackground._static_layer``, so it is only rebuilt during state
        transitions.  The per-frame pulse scale is applied when the pixmap is drawn.
        """
        dpr = self.devicePixelRatioF()
        s = max(1, int(base_scale))
        key = (s, dpr, self.eye_offset, tuple(tuple(int(c) // 3 for c in rgb) for rgb in colors))
        hit = self._layers.get(name)
        if hit is not None and hit[0] == key:
            return hit[1], hit[2]
        m = margin_px / s
        rect = bounds.adjusted(-m, -m, m, m)
        pm = QPixmap(math.ceil(rect.width() * s * dpr), math.ceil(rect.height() * s * dpr))
        pm.setDevicePixelRatio(dpr)
        pm.fill(QColor(0, 0, 0, 0))
        lp = QPainter(pm)
        lp.setRenderHint(QPainter.RenderHint.Antialiasing)
        lp.scale(s, s)
        lp.translate(-rect.left(), -rect.top())
        render(lp, 1.0 / s)
        lp.end()
        # Exact target rect for the pixmap's (rounded-up) pixel size.
        rect = QRectF(rect.left(), rect.top(), pm.width() / dpr / s, pm.height() / dpr / s)
        self._layers[name] = (key, rect, pm)
        return rect, pm

    def _render_under(self, p: QPainter, px: float, prim, sec) -> None:
        """Depth copy, brain stem and foliated cerebellum (everything behind the cortex)."""
        # Depth layer: faint offset copy creates volume (and parallax for VR).
        p.save()
        p.translate(-self.eye_offset * 0.15 * px, 0.025)
        p.setBrush(theme.qcolor(theme.darken(prim, 0.5), 60))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawPath(self._cerebrum)
        p.restore()

        # Cerebellum & stem
        cb = QRadialGradient(QPointF(-0.62, 0.38), 0.35)
        cb.setColorAt(0, theme.qcolor(theme.lighten(sec, 0.2), 150))
        cb.setColorAt(1, theme.qcolor(prim, 70))
        p.setBrush(cb)
        p.setPen(QPen(theme.qcolor(sec, 160), 1.2 * px))
        p.drawPath(self._stem)
        p.drawPath(self._cerebellum)
        p.save()
        p.setClipPath(self._cerebellum)
        p.setPen(QPen(theme.qcolor(theme.lighten(sec, 0.4), 120), 1.0 * px))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(self._folia)
        p.restore()

    def _paint_brain_body(self, p: QPainter, snap: BrainSnapshot, scale: float, base_scale: float) -> None:
        prim, sec = snap.primary, snap.secondary
        pulse = snap.pulse
        px = 1.0 / scale  # one pixel in normalised units
        detail = self._detail_pixmap(base_scale)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        # Depth layer, cerebellum and stem only change with the palette: cached.
        under_bounds = (self._cerebrum.boundingRect().translated(0, 0.025)
                        .united(self._stem.boundingRect()).united(self._cerebellum.boundingRect()))
        rect, pm = self._layer("under", base_scale, (prim, sec), 4 + abs(self.eye_offset), under_bounds,
                               lambda lp, lpx: self._render_under(lp, lpx, prim, sec))
        p.drawPixmap(rect, pm, QRectF(pm.rect()))

        # Cerebrum volume shading
        body = QRadialGradient(QPointF(0.15, -0.35), 1.25)
        body.setColorAt(0.0, theme.qcolor(theme.lighten(sec, 0.45), 150 + 50 * pulse))
        body.setColorAt(0.35, theme.qcolor(theme.mix(prim, sec, 0.5), 120))
        body.setColorAt(0.8, theme.qcolor(theme.darken(prim, 0.2), 95))
        body.setColorAt(1.0, theme.qcolor(theme.darken(prim, 0.55), 120))
        p.setBrush(body)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawPath(self._cerebrum)

        p.save()
        p.setClipPath(self._cerebrum)
        # Gyri: cached emboss layer (dark groove + bright ridge)
        p.save()
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.setOpacity(0.5 + 0.3 * pulse)
        p.drawPixmap(self._detail_rect, detail, QRectF(0, 0, detail.width(), detail.height()))
        p.restore()

        # Neural activations
        p.setPen(Qt.PenStyle.NoPen)
        hot = theme.lighten(sec, 0.6)
        for x, y, life, max_life, size in self._activations:
            k = life / max_life
            env = math.sin(k * math.pi)
            r = (0.05 + 0.07 * size) * (0.6 + env)
            g = QRadialGradient(QPointF(x, y), r)
            g.setColorAt(0, theme.qcolor(hot, 235 * env))
            g.setColorAt(0.35, theme.qcolor(sec, 120 * env))
            g.setColorAt(1, theme.qcolor(sec, 0))
            p.setBrush(g)
            p.drawEllipse(QPointF(x, y), r, r)

        # Specular highlight
        spec = QRadialGradient(QPointF(0.2, -0.5), 0.5)
        spec.setColorAt(0, QColor(255, 255, 255, 55))
        spec.setColorAt(1, QColor(255, 255, 255, 0))
        p.setBrush(spec)
        p.drawEllipse(QPointF(0.2, -0.5), 0.6, 0.35)
        p.restore()

        # Rim light / holographic outline: cached strokes.  The wide halo is stored
        # opaque and its pulsing alpha is applied as the pixmap's opacity.
        rim = theme.lighten(sec, 0.3)
        for name, width, alpha in (("halo", 7.0, 35 + 50 * snap.glow * pulse), ("rim", 2.2, 255)):
            rect, pm = self._layer(name, base_scale, (rim,), width, self._cerebrum.boundingRect(),
                                   lambda lp, lpx, w=width, a=(255 if name == "halo" else 210):
                                   self._stroke_cerebrum(lp, w * lpx, theme.qcolor(rim, a)))
            p.setOpacity(min(1.0, alpha / 255))
            p.drawPixmap(rect, pm, QRectF(pm.rect()))
        p.setOpacity(1.0)

        # Electric arcs
        for pts, life in self._arcs:
            path = QPainterPath(QPointF(*pts[0]))
            for q in pts[1:]:
                path.lineTo(QPointF(*q))
            a = life / 0.18
            p.setPen(QPen(theme.qcolor(sec, 90 * a), 6 * px))
            p.drawPath(path)
            p.setPen(QPen(QColor(255, 255, 255, int(240 * a)), 1.4 * px))
            p.drawPath(path)

    def _stroke_cerebrum(self, p: QPainter, width: float, color: QColor) -> None:
        p.setPen(QPen(color, width))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(self._cerebrum)

    def _paint_particles(self, p: QPainter, xf: QTransform, snap: BrainSnapshot) -> None:
        if not len(self._particles):
            return
        sec = snap.secondary
        size = snap.particle_size
        p.setPen(Qt.PenStyle.NoPen)
        color = theme.lighten(sec, 0.35)
        parallax = self.eye_offset * 0.35
        pts = self._particles
        k = pts[:, 4] / pts[:, 5]
        # Map to pixels in one vectorised step (affine transform).
        px = xf.m11() * pts[:, 0] + xf.m21() * pts[:, 1] + xf.dx() + parallax
        py = xf.m12() * pts[:, 0] + xf.m22() * pts[:, 1] + xf.dy()
        # Bucket by fade level: one batched draw call per level.
        draw_dots(p, px, py, k, 6, lambda level: (theme.qcolor(color, 200 * level), size * (0.4 + 0.8 * level)))

    def _paint_hud(self, p: QPainter, cx: float, cy: float, radius: float, snap: BrainSnapshot) -> None:
        sec = snap.secondary
        hud = theme.mix(sec, (80, 220, 255), 0.45)
        c = QPointF(cx, cy)
        p.setBrush(Qt.BrushStyle.NoBrush)

        # Outer segmented ring (rotating clockwise)
        r1 = radius * 0.98
        rect1 = QRectF(cx - r1, cy - r1, 2 * r1, 2 * r1)
        p.setPen(QPen(theme.qcolor(hud, 150), 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap))
        for k in range(6):
            start = (self._ring_angle + k * 60) * 16
            p.drawArc(rect1, int(-start), int(-40 * 16))

        # Tick scale
        r2 = radius * 0.91
        p.setPen(QPen(theme.qcolor(hud, 70), 1))
        ang = np.radians(np.arange(120) * 3 - self._ring_angle * 0.25)
        inner = np.where(np.arange(120) % 10 == 0, r2 - 7, r2 - 3)
        cos, sin = np.cos(ang), np.sin(ang)
        p.drawLines([QLineF(cx + c * i, cy + s * i, cx + c * r2, cy + s * r2)
                     for c, s, i in zip(cos, sin, inner)])

        # Activity arc (left) and transition arc (right)
        r3 = radius * 0.84
        rect3 = QRectF(cx - r3, cy - r3, 2 * r3, 2 * r3)
        p.setPen(QPen(QColor(255, 255, 255, 22), 4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawArc(rect3, 100 * 16, 160 * 16)
        p.drawArc(rect3, -80 * 16, 160 * 16)
        p.setPen(QPen(theme.qcolor(theme.lighten(sec, 0.2), 230), 4, Qt.PenStyle.SolidLine,
                      Qt.PenCapStyle.RoundCap))
        p.drawArc(rect3, 260 * 16, int(-160 * 16 * snap.activity / 100))
        p.setPen(QPen(theme.qcolor(theme.lighten(snap.primary, 0.3), 230), 4, Qt.PenStyle.SolidLine,
                      Qt.PenCapStyle.RoundCap))
        p.drawArc(rect3, -80 * 16, int(160 * 16 * snap.progress))

        # Inner counter-rotating dashed ring
        r4 = radius * 0.76
        pen = QPen(theme.qcolor(hud, 90), 1.2, Qt.PenStyle.CustomDashLine)
        pen.setDashPattern([2, 6])
        pen.setDashOffset(-self._ring_angle * 0.8)
        p.setPen(pen)
        p.drawEllipse(c, r4, r4)

        # Sweeping radar line
        ang = math.radians(self._ring_angle * 2.2)
        grad = QLinearGradient(c, QPointF(cx + math.cos(ang) * r2, cy + math.sin(ang) * r2))
        grad.setColorAt(0, theme.qcolor(hud, 0))
        grad.setColorAt(1, theme.qcolor(hud, 120))
        p.setPen(QPen(QBrush(grad), 1.4))
        p.drawLine(c, QPointF(cx + math.cos(ang) * r2, cy + math.sin(ang) * r2))

        # Small labels on the arcs
        p.setFont(theme.mono_font(7.5, QFont.Weight.Bold))
        p.setPen(theme.qcolor(hud, 200))
        p.drawText(QRectF(cx - r3 - 4, cy - r3 * 0.98, 120, 14), Qt.AlignmentFlag.AlignLeft, "ACTIVITY")
        p.drawText(QRectF(cx + r3 - 116, cy + r3 * 0.88, 120, 14), Qt.AlignmentFlag.AlignRight, "SYNC")

    def _paint_readouts(self, p: QPainter, w: float, h: float, snap: BrainSnapshot) -> None:
        sec = snap.secondary
        hud = theme.mix(sec, (80, 220, 255), 0.45)
        target = WAVES[snap.target_index]
        # Corner brackets
        p.setPen(QPen(theme.qcolor(hud, 160), 1.4))
        m, L = 8, 18
        for (x, y, dx, dy) in ((m, m, 1, 1), (w - m, m, -1, 1), (m, h - m, 1, -1), (w - m, h - m, -1, -1)):
            p.drawLine(QPointF(x, y), QPointF(x + L * dx, y))
            p.drawLine(QPointF(x, y), QPointF(x, y + L * dy))

        p.setFont(theme.mono_font(8, QFont.Weight.Bold))
        p.setPen(theme.qcolor(hud, 220))
        p.drawText(QRectF(16, 12, 220, 16), Qt.AlignmentFlag.AlignLeft, "NEURAL CORE // HOLO-VIEW")
        p.setPen(theme.TEXT_DIM)
        p.setFont(theme.mono_font(7.5))
        p.drawText(QRectF(16, 28, 260, 14), Qt.AlignmentFlag.AlignLeft,
                   f"PULSE {snap.pulse_hz:4.2f} Hz   GLOW {snap.glow * 100:3.0f}%")

        p.setFont(theme.ui_font(20, QFont.Weight.Black))
        p.setPen(theme.qcolor(theme.lighten(sec, 0.35)))
        p.drawText(QRectF(w - 236, 8, 220, 32), Qt.AlignmentFlag.AlignRight,
                   f"{target.symbol} {target.name.upper()}")
        p.setFont(theme.mono_font(8))
        p.setPen(theme.TEXT_DIM)
        p.drawText(QRectF(w - 236, 40, 220, 14), Qt.AlignmentFlag.AlignRight,
                   f"{target.range_label}  ·  SYNC {snap.progress * 100:3.0f}%")

        p.setFont(theme.mono_font(7.5))
        p.drawText(QRectF(16, h - 26, 200, 14), Qt.AlignmentFlag.AlignLeft,
                   f"T+{snap.time:7.1f}s   {self.fps:4.0f} FPS")
        p.drawText(QRectF(w - 216, h - 26, 200, 14), Qt.AlignmentFlag.AlignRight,
                   "SIMULATION — NOT A BRAIN READING")
        if snap.paused:
            p.setFont(theme.ui_font(16, QFont.Weight.Black))
            p.setPen(QColor(255, 255, 255, 220))
            p.drawText(QRectF(0, h * 0.5 - 16, w, 32), Qt.AlignmentFlag.AlignCenter, "❚❚  PAUSED")

    def _paint_caption(self, p: QPainter, w: float, h: float, sec) -> None:
        p.setFont(theme.ui_font(10, QFont.Weight.DemiBold))
        metrics = p.fontMetrics()
        max_w = int(w * 0.86)
        rect = metrics.boundingRect(0, 0, max_w, 200, int(Qt.TextFlag.TextWordWrap), self.caption)
        box = QRectF((w - rect.width()) / 2 - 12, h - rect.height() - 48, rect.width() + 24, rect.height() + 12)
        p.setPen(QPen(theme.qcolor(sec, 150), 1))
        p.setBrush(QColor(0, 0, 0, 160))
        p.drawRoundedRect(box, 8, 8)
        p.setPen(theme.TEXT)
        p.drawText(box.adjusted(12, 6, -12, -6), int(Qt.TextFlag.TextWordWrap | Qt.AlignmentFlag.AlignCenter),
                   self.caption)
