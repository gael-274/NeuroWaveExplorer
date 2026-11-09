"""
OpenGL 3D rotating brain model (PyQtGraph + PyOpenGL).

The mesh is generated procedurally:

* two hemispheres – deformed ellipsoids separated by a longitudinal fissure,
* cortical folding – a sum of 3D sinusoids displacing vertices along their
  normals (gyri and sulci),
* a cerebellum and brain stem.

Per-vertex colours are recomputed every frame (vectorised NumPy) to blend the
wave palette, pulse at the wave rate and light up travelling activation
"hot-spots".  Neurons and synapses inside the volume are rendered as GL point
sprites and line segments, and the camera orbits continuously.  Rendering is
GPU accelerated through OpenGL; if OpenGL is unavailable the module reports
``GL_AVAILABLE = False`` and the UI hides the 3D view.
"""

from __future__ import annotations

import logging

import numpy as np

from app.models.brain_state import BrainSnapshot

log = logging.getLogger("neurowave.gl")

try:
    import pyqtgraph.opengl as gl
    from pyqtgraph.opengl import MeshData
    GL_AVAILABLE = True
    GL_ERROR = ""
except Exception as exc:  # pragma: no cover - depends on host OpenGL
    gl = None
    MeshData = None
    GL_AVAILABLE = False
    GL_ERROR = str(exc)


def _ellipsoid(rows: int, cols: int, radii, center, fold: float, seed: int):
    md = MeshData.sphere(rows=rows, cols=cols, radius=1.0)
    v = md.vertexes().copy()
    f = md.faces().copy()
    n = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
    rng = np.random.default_rng(seed)
    disp = np.zeros(len(v))
    for _ in range(7):
        k = rng.normal(0, 1, 3)
        k = k / np.linalg.norm(k) * rng.uniform(7, 13)
        disp += np.sin(n @ k + rng.uniform(0, 2 * np.pi))
    disp = np.abs(disp) / 7.0          # ridged noise → sulci appear as sharp creases
    v = n * (1.0 + fold * (disp[:, None] - 0.5))
    v = v * np.asarray(radii) + np.asarray(center)
    return v, f, disp


if GL_AVAILABLE:

    class Brain3DView(gl.GLViewWidget):
        """Self-rotating holographic brain rendered with OpenGL."""

        def __init__(self, parent=None) -> None:
            super().__init__(parent)
            self.setBackgroundColor((4, 7, 16, 255))
            self.setCameraPosition(distance=6.2, elevation=14, azimuth=35)
            self._t = 0.0
            self._rng = np.random.default_rng(5)
            self._build_scene()

        def _build_scene(self) -> None:
            grid = gl.GLGridItem()
            grid.setSize(10, 10)
            grid.setSpacing(0.5, 0.5)
            grid.translate(0, 0, -1.55)
            grid.setColor((80, 220, 255, 40))
            self.addItem(grid)

            parts = [
                # left / right hemispheres (x = front-back, y = left-right, z = up)
                _ellipsoid(44, 60, (1.45, 0.62, 1.0), (0.0, 0.66, 0.15), 0.16, 1),
                _ellipsoid(44, 60, (1.45, 0.62, 1.0), (0.0, -0.66, 0.15), 0.16, 2),
                # cerebellum
                _ellipsoid(22, 30, (0.55, 0.95, 0.38), (-1.0, 0.0, -0.75), 0.05, 3),
                # brain stem
                _ellipsoid(14, 18, (0.22, 0.22, 0.7), (-0.45, 0.0, -1.05), 0.0, 4),
            ]
            verts, faces, folds, offset = [], [], [], 0
            for v, f, d in parts:
                verts.append(v)
                faces.append(f + offset)
                folds.append(d)
                offset += len(v)
            self._verts = np.vstack(verts).astype(np.float32)
            self._faces = np.vstack(faces).astype(np.int32)
            self._fold = np.concatenate(folds)
            self._colors = np.ones((len(self._verts), 4), dtype=np.float32)
            self._meshdata = MeshData(vertexes=self._verts, faces=self._faces, vertexColors=self._colors)
            # The "edgeHilight" shader keeps faces that point at the camera dim and brightens
            # silhouettes – a classic holographic look for a translucent model.
            self._mesh = gl.GLMeshItem(meshdata=self._meshdata, smooth=True, shader="edgeHilight",
                                       glOptions="additive")
            self.addItem(self._mesh)

            # Neurons inside the volume
            n = 260
            pts = self._rng.normal(0, 1, (n, 3))
            pts /= np.linalg.norm(pts, axis=1, keepdims=True)
            pts *= self._rng.uniform(0.2, 0.92, (n, 1)) ** 0.5
            pts *= np.array([1.35, 1.15, 0.9])
            pts[:, 2] += 0.15
            self._neurons = pts.astype(np.float32)
            self._scatter = gl.GLScatterPlotItem(pos=self._neurons, size=3, pxMode=True,
                                                 color=(1, 1, 1, 0.5))
            self._scatter.setGLOptions("additive")
            self.addItem(self._scatter)

            # Synapses between nearby neurons
            d = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
            iu = np.triu_indices(n, 1)
            mask = d[iu] < 0.42
            segs = np.stack([pts[iu[0][mask]], pts[iu[1][mask]]], axis=1).reshape(-1, 3)
            self._lines = gl.GLLinePlotItem(pos=segs.astype(np.float32), mode="lines",
                                            color=(0.4, 0.9, 1.0, 0.18), width=1, antialias=True)
            self._lines.setGLOptions("additive")
            self.addItem(self._lines)
            self._hotspots = np.zeros((0, 4))   # x, y, z, life
            self._frame = 0

        def advance(self, dt: float, snap: BrainSnapshot) -> None:
            if not self.isVisible():
                return
            self._t += dt
            self._frame += 1
            if dt > 0:
                self.orbit(dt * (6 + 10 * snap.speed), 0)
                self._update_hotspots(dt, snap)
            prim = np.array(snap.primary) / 255.0
            sec = np.array(snap.secondary) / 255.0
            pulse = snap.pulse

            # Vertex colours: ridges take the secondary colour, sulci the primary.
            fold = self._fold[:, None]
            base = prim * (1 - fold) + sec * fold
            intensity = 0.38 + 0.17 * pulse * snap.glow
            col = base * intensity
            if len(self._hotspots):
                d2 = ((self._verts[:, None, :] - self._hotspots[None, :, :3]) ** 2).sum(-1)
                heat = (np.exp(-d2 / 0.06) * np.sin(np.clip(self._hotspots[:, 3], 0, 1) * np.pi)).sum(1)
                col = col + (sec * 0.6 + 0.4)[None, :] * np.clip(heat, 0, 1.5)[:, None] * 0.75
            self._colors[:, :3] = np.clip(col, 0, 1)
            self._colors[:, 3] = 0.7
            self._meshdata.setVertexColors(self._colors)
            self._mesh.meshDataChanged()

            s = 1 + 0.02 * (pulse - 0.5)
            self._mesh.resetTransform()
            self._mesh.scale(s, s, s)

            glow = np.clip(np.concatenate([sec * 0.7 + 0.3, [0.25 + 0.3 * pulse]]), 0, 1)
            sizes = 2 + 2.5 * snap.arousal + 1.5 * pulse
            self._scatter.setData(color=tuple(glow), size=sizes)
            self._lines.setData(color=(*np.clip(prim * 0.6 + 0.4, 0, 1), 0.10 + 0.18 * snap.arousal))

        def _update_hotspots(self, dt: float, snap: BrainSnapshot) -> None:
            rate = 1.5 + 14 * snap.arousal
            k = self._rng.poisson(rate * dt)
            if k:
                idx = self._rng.integers(0, len(self._verts), k)
                new = np.column_stack([self._verts[idx], np.ones(k)])
                self._hotspots = np.vstack([self._hotspots, new])[-24:]
            if len(self._hotspots):
                self._hotspots[:, 3] -= dt * (0.8 + snap.speed)
                self._hotspots = self._hotspots[self._hotspots[:, 3] > 0]

else:  # pragma: no cover

    class Brain3DView:  # type: ignore[no-redef]
        """Placeholder type so imports succeed when OpenGL is missing."""

        def __init__(self, *_a, **_k) -> None:
            raise RuntimeError(f"OpenGL unavailable: {GL_ERROR}")
