"""
Animated neural-network background.

Renders the full-window backdrop: a slowly morphing radial gradient, a field
of drifting neurons connected by synapses that fade with distance, action
potentials travelling along synapses, ambient particles and a subtle HUD
grid.  New neurons "grow" in (scale + connection fade) whenever the
brainwave state changes, producing the neural-network growth animation.

All per-frame maths is vectorised with NumPy; drawing is batched by alpha
bucket to keep QPainter calls low.
"""

from __future__ import annotations

import math
from typing import List

import numpy as np
from PyQt6.QtCore import QLineF, QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QPixmap, QRadialGradient, QLinearGradient
from PyQt6.QtWidgets import QWidget

from app.models.brain_state import BrainSnapshot
from app.ui import theme
from app.visualization.fastdraw import draw_dots, to_polygon


class NeuralBackground(QWidget):
    NODE_COUNT = 78
    PARTICLE_COUNT = 110
    LINK_DISTANCE = 165.0
    HALO_SPRITE_R = 40.0  # firing halos reach ~38 px; the sprite is scaled down to size

    def __init__(self, parent=None, seed: int = 3) -> None:
        super().__init__(parent)
        self._rng = np.random.default_rng(seed)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self._snap: BrainSnapshot | None = None
        self._t = 0.0
        self._init_nodes()
        self._pulses: List[list] = []  # [i, j, progress, speed]
        self.quality = 1.0  # 0.35..1, lowered automatically on slow machines
        # Performance mode (opt-in): thinner synapses without the faintest tier, half the dust.
        self.performance_mode = False
        self._layer_cache: QPixmap | None = None
        self._sprites: dict = {}
        self._layer_key = None
        self.frames_painted = 0  # the backdrop repaints once per window frame: the app's FPS source

    # ------------------------------------------------------------------ setup
    def _init_nodes(self) -> None:
        rng = self._rng
        n, m = self.NODE_COUNT, self.PARTICLE_COUNT
        self._pos = rng.uniform(0, 1, (n, 2))
        self._vel = rng.normal(0, 1, (n, 2)) * 0.004
        self._age = rng.uniform(0.6, 1.0, n)          # growth factor 0..1
        self._fire = np.zeros(n)                      # firing flash 0..1
        self._p_pos = rng.uniform(0, 1, (m, 2))
        self._p_vel = rng.normal(0, 1, (m, 2)) * 0.01
        self._p_phase = rng.uniform(0, 2 * np.pi, m)

    def grow(self, fraction: float = 0.35) -> None:
        """Respawn a fraction of neurons so they visibly grow into the network."""
        n = self.NODE_COUNT
        idx = self._rng.choice(n, int(n * fraction), replace=False)
        self._pos[idx] = self._rng.uniform(0, 1, (len(idx), 2))
        self._age[idx] = 0.0
        self._fire[idx] = 1.0

    def reset(self) -> None:
        self._init_nodes()
        self._age[:] = 0.0
        self._pulses.clear()

    # ------------------------------------------------------------------ animation
    def advance(self, dt: float, snap: BrainSnapshot) -> None:
        self._snap = snap
        if dt <= 0:
            self.update()
            return
        self._t += dt
        speed = snap.speed
        rng = self._rng

        # Neurons drift and bounce gently inside the unit square.
        self._vel += rng.normal(0, 1, self._vel.shape) * 0.0009 * speed * dt * 60
        self._vel *= 0.995
        self._pos += self._vel * dt * speed * 2.0
        for axis in (0, 1):
            low = self._pos[:, axis] < 0
            high = self._pos[:, axis] > 1
            self._vel[low | high, axis] *= -1
            self._pos[:, axis] = np.clip(self._pos[:, axis], 0, 1)

        self._age = np.minimum(1.0, self._age + dt * 0.6)
        self._fire = np.maximum(0.0, self._fire - dt * (1.5 + speed))

        # Spawn action potentials – rate scales with arousal/speed.
        spawn_rate = 2.0 + 22.0 * snap.arousal ** 1.4
        n_spawn = rng.poisson(spawn_rate * dt)
        if n_spawn and len(self._links) > 0:
            picks = rng.integers(0, len(self._links), n_spawn)
            for k in picks:
                i, j = self._links[k]
                self._pulses.append([int(i), int(j), 0.0, 0.6 + speed * 0.9])
        alive = []
        for pulse in self._pulses:
            pulse[2] += dt * pulse[3]
            if pulse[2] < 1.0:
                alive.append(pulse)
            else:
                self._fire[pulse[1]] = 1.0
        self._pulses = alive[-160:]

        # Ambient particles: curl-ish flow field whose turbulence follows the state.
        p = self._p_pos
        ang = (np.sin(p[:, 1] * 6 + self._t * 0.3 * speed) + np.cos(p[:, 0] * 5 - self._t * 0.2)) * math.pi
        flow = np.stack([np.cos(ang), np.sin(ang)], axis=1)
        self._p_vel = self._p_vel * 0.96 + flow * 0.0009 * speed
        self._p_pos = (p + self._p_vel * dt * 60 * 0.35) % 1.0
        self._p_phase += dt * (1 + speed * 2)
        self.update()

    @property
    def _links(self) -> np.ndarray:
        return getattr(self, "_cached_links", np.empty((0, 2), dtype=int))

    # ------------------------------------------------------------------ painting
    def paintEvent(self, event) -> None:
        self.frames_painted += 1
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        snap = self._snap
        prim = snap.primary if snap else (29, 233, 182)
        sec = snap.secondary if snap else (0, 229, 255)
        glow = snap.glow if snap else 0.6

        # Static layer (colour field + HUD grid) is cached and only re-rendered when
        # the palette changes, i.e. during state transitions.
        p.drawPixmap(0, 0, self._static_layer(w, h, prim, sec, glow))

        # Synapses
        pts = self._pos * np.array([w, h])
        diff = pts[:, None, :] - pts[None, :, :]
        dist = np.sqrt((diff ** 2).sum(-1))
        iu = np.triu_indices(len(pts), 1)
        d = dist[iu]
        mask = d < self.LINK_DISTANCE
        ii, jj, dd = iu[0][mask], iu[1][mask], d[mask]
        self._cached_links = np.stack([ii, jj], axis=1) if len(ii) else np.empty((0, 2), dtype=int)
        strength = (1 - dd / self.LINK_DISTANCE) * np.minimum(self._age[ii], self._age[jj])
        buckets = np.digitize(strength, [0.2, 0.4, 0.6, 0.8])
        perf = self.performance_mode
        # Performance mode drops the faintest tier (alpha 10, about a third of all links)
        # and strokes the rest thinner.  Pulses still spawn on every link.
        for b in range(1 if perf else 0, 5):
            sel = buckets == b
            if not sel.any():
                continue
            alpha = 10 + b * 18
            width = 0.5 + b * 0.1 if perf else 0.8 + b * 0.15
            p.setPen(QPen(theme.qcolor(theme.mix(prim, sec, 0.5), alpha), width))
            lines = [QLineF(pts[i, 0], pts[i, 1], pts[j, 0], pts[j, 1]) for i, j in zip(ii[sel], jj[sel])]
            p.drawLines(lines)

        # Action potentials travelling along synapses (one cached glow sprite each)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        if self._pulses:
            head = self._sprite("pulse", theme.lighten(sec, 0.55), 230, sec, 9)
            arr = np.array(self._pulses)
            i, j, prog = arr[:, 0].astype(int), arr[:, 1].astype(int), arr[:, 2]
            hx = pts[i, 0] + (pts[j, 0] - pts[i, 0]) * prog
            hy = pts[i, 1] + (pts[j, 1] - pts[i, 1]) * prog
            for x, y in zip(hx, hy):
                p.drawPixmap(QRectF(x - 9, y - 9, 18, 18), head, QRectF(head.rect()))

        # Neurons: firing halos from a sprite, cores batched by (age, fire) level.
        fire_q = np.round(self._fire * 4) / 4
        age_q = np.round(self._age * 6) / 6
        radius = (1.6 + 2.4 * age_q) * (1 + fire_q * 0.9)
        firing = np.nonzero(self._fire > 0.05)[0]
        if len(firing):
            halo = self._sprite("halo", theme.lighten(sec, 0.4), 255, sec, self.HALO_SPRITE_R)
            for k in firing:
                hr = (1.6 + 2.4 * self._age[k]) * (1 + self._fire[k] * 0.9) * 5
                p.setOpacity(min(1.0, 140 * self._fire[k] / 255))
                p.drawPixmap(QRectF(pts[k, 0] - hr, pts[k, 1] - hr, 2 * hr, 2 * hr), halo, QRectF(halo.rect()))
            p.setOpacity(1.0)
        pen = QPen()
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        for a, f in set(zip(age_q.tolist(), fire_q.tolist())):
            sel = (age_q == a) & (fire_q == f)
            pen.setColor(theme.qcolor(theme.lighten(prim, 0.35 + 0.5 * f), 90 + 140 * a))
            pen.setWidthF(2 * float(radius[sel][0]))
            p.setPen(pen)
            p.drawPoints(to_polygon(pts[sel, 0], pts[sel, 1]))

        # Ambient particles, grouped by twinkle level
        size = (snap.particle_size if snap else 3.5) * 0.55
        density = snap.particle_density if snap else 1.0
        count = int(min(self.PARTICLE_COUNT, self.PARTICLE_COUNT * 0.45 * density) * self.quality
                    * (0.5 if perf else 1.0))
        pp = self._p_pos[:count] * np.array([w, h])
        twinkle = 0.5 + 0.5 * np.sin(self._p_phase[:count])
        dust = theme.lighten(sec, 0.3)
        draw_dots(p, pp[:, 0], pp[:, 1], twinkle, 8,
                  lambda tw: (theme.qcolor(dust, 25 + 70 * tw), size * (0.6 + tw * 0.6)))

        p.end()

    def _sprite(self, name: str, center, center_alpha: float, edge, radius: float) -> QPixmap:
        """Radial glow (``center`` → transparent ``edge``) cached per colour, drawn as a blit."""
        dpr = self.devicePixelRatioF()
        key = (name, dpr, radius, tuple(int(c) // 3 for c in center), tuple(int(c) // 3 for c in edge))
        pm = self._sprites.get(key)
        if pm is None:
            if len(self._sprites) > 64:  # colours drift during transitions
                self._sprites.clear()
            size = math.ceil(2 * radius * dpr)
            pm = QPixmap(size, size)
            pm.setDevicePixelRatio(dpr)
            pm.fill(QColor(0, 0, 0, 0))
            sp = QPainter(pm)
            sp.setRenderHint(QPainter.RenderHint.Antialiasing)
            g = QRadialGradient(QPointF(radius, radius), radius)
            g.setColorAt(0, theme.qcolor(center, center_alpha))
            g.setColorAt(1, theme.qcolor(edge, 0))
            sp.setPen(Qt.PenStyle.NoPen)
            sp.setBrush(g)
            sp.drawEllipse(QPointF(radius, radius), radius, radius)
            sp.end()
            self._sprites[key] = pm
        return pm

    # ------------------------------------------------------------------ cached layers
    def _static_layer(self, w: int, h: int, prim, sec, glow: float) -> QPixmap:
        dpr = self.devicePixelRatioF()
        key = (w, h, dpr, tuple(int(c) // 3 for c in prim), tuple(int(c) // 3 for c in sec), round(glow, 2))
        if self._layer_cache is not None and self._layer_key == key:
            return self._layer_cache
        pm = QPixmap(int(w * dpr), int(h * dpr))
        pm.setDevicePixelRatio(dpr)
        p = QPainter(pm)
        # Smooth gradients are rendered at quarter resolution and scaled up.
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.drawImage(QRectF(0, 0, w, h), self._color_field(w, h, prim, sec, glow))
        p.setPen(QPen(QColor(120, 170, 255, 9), 1))
        step = 48
        for x in range(0, w, step):
            p.drawLine(x, 0, x, h)
        for y in range(0, h, step):
            p.drawLine(0, y, w, y)
        p.end()
        self._layer_cache, self._layer_key = pm, key
        return pm

    @staticmethod
    def _color_field(w: int, h: int, prim, sec, glow: float) -> QImage:
        sw, sh = max(8, w // 4), max(8, h // 4)
        img = QImage(sw, sh, QImage.Format.Format_RGB32)
        p = QPainter(img)
        base = QLinearGradient(0, 0, 0, sh)
        base.setColorAt(0, QColor(5, 8, 20))
        base.setColorAt(1, QColor(2, 4, 10))
        p.fillRect(img.rect(), base)
        rad = QRadialGradient(QPointF(sw * 0.5, sh * 0.45), max(sw, sh) * 0.65)
        rad.setColorAt(0.0, theme.qcolor(theme.darken(prim, 0.35), 70 + 30 * glow))
        rad.setColorAt(0.45, theme.qcolor(theme.darken(sec, 0.7), 35))
        rad.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.fillRect(img.rect(), rad)
        corner = QRadialGradient(QPointF(sw * 0.05, sh), sw * 0.5)
        corner.setColorAt(0, theme.qcolor(theme.darken(sec, 0.5), 45))
        corner.setColorAt(1, QColor(0, 0, 0, 0))
        p.fillRect(img.rect(), corner)
        vig = QRadialGradient(QPointF(sw * 0.5, sh * 0.5), max(sw, sh) * 0.75)
        vig.setColorAt(0.6, QColor(0, 0, 0, 0))
        vig.setColorAt(1.0, QColor(0, 0, 0, 150))
        p.fillRect(img.rect(), vig)
        p.end()
        return img
