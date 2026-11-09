"""
Brain state engine – smooth transitions between simulated brainwave modes.

The engine maintains a *mixture vector* of five band weights (δ, θ, α, β, γ).
Selecting a mode does not switch instantly; instead the weights glide towards
a target distribution with an exponential time constant.  Every derived
quantity – colours, animation tempo, pulse rate, particle behaviour, the
activity percentage – is a weighted blend of the per-band parameters, which
gives continuous colour morphing and seamless visual transitions for free.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from app.models.brainwave import DEFAULT_WAVE_INDEX, EMOTION_AXES, WAVES, WaveState

RGBf = Tuple[float, float, float]


@dataclass
class BrainSnapshot:
    """Immutable-by-convention view of the brain state for one rendered frame."""

    time: float                 # simulated seconds since start (pause-aware)
    weights: np.ndarray         # band mixture (sums to 1)
    target_index: int
    dominant_index: int
    progress: float             # 0..1 – how far the transition to the target has progressed
    primary: RGBf
    secondary: RGBf
    speed: float
    pulse_hz: float
    pulse: float                # current pulse value 0..1 (smooth, frequency-locked)
    peak_hz: float              # representative oscillation frequency
    particle_size: float
    particle_density: float
    glow: float
    arousal: float
    activity: float             # 0..100 %
    emotions: np.ndarray        # aligned with EMOTION_AXES
    paused: bool = False

    @property
    def target(self) -> WaveState:
        return WAVES[self.target_index]

    @property
    def dominant(self) -> WaveState:
        return WAVES[self.dominant_index]


class BrainStateEngine:
    """Simulates the evolution of the band mixture over time."""

    #: Fraction of the target distribution that "leaks" into neighbouring bands;
    #: real EEG is never a pure single band.
    NEIGHBOUR_LEAK = 0.07

    def __init__(self, transition_tau: float = 1.1, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)
        self.transition_tau = transition_tau
        n = len(WAVES)
        self._primary = np.array([w.primary_rgb for w in WAVES], dtype=float)
        self._secondary = np.array([w.secondary_rgb for w in WAVES], dtype=float)
        self._speed = np.array([w.speed for w in WAVES])
        self._pulse_hz = np.array([w.visual_pulse_hz for w in WAVES])
        self._log_peak = np.log(np.array([w.peak_hz for w in WAVES]))
        self._psize = np.array([w.particle_size for w in WAVES])
        self._pdens = np.array([w.particle_density for w in WAVES])
        self._glow = np.array([w.glow for w in WAVES])
        self._arousal = np.array([w.arousal for w in WAVES])
        self._emotions = np.array([[w.emotions[a] for a in EMOTION_AXES] for w in WAVES])
        self._n = n
        self.reset()

    # ------------------------------------------------------------------ control
    def reset(self, index: int = DEFAULT_WAVE_INDEX) -> None:
        self.time = 0.0
        self._pulse_phase = 0.0
        self.target_index = index
        self.weights = self._target_vector(index)
        self._activity_noise = 0.0
        self._emotion_noise = np.zeros(len(EMOTION_AXES))

    def set_target(self, index: int) -> bool:
        """Begin a transition to ``index``. Returns ``True`` if the target changed."""
        index = int(np.clip(index, 0, self._n - 1))
        changed = index != self.target_index
        self.target_index = index
        return changed

    def _target_vector(self, index: int) -> np.ndarray:
        vec = np.zeros(self._n)
        vec[index] = 1.0
        if index > 0:
            vec[index - 1] += self.NEIGHBOUR_LEAK
        if index < self._n - 1:
            vec[index + 1] += self.NEIGHBOUR_LEAK
        vec += 0.01  # tonic background activity in every band
        return vec / vec.sum()

    # ------------------------------------------------------------------ update
    def update(self, dt: float) -> None:
        """Advance the simulation by ``dt`` seconds."""
        if dt <= 0:
            return
        self.time += dt
        target = self._target_vector(self.target_index)
        alpha = 1.0 - math.exp(-dt / self.transition_tau)
        self.weights = self.weights + (target - self.weights) * alpha
        self.weights /= self.weights.sum()

        # Pulse phase integrates the (blended) pulse frequency so that the pulse
        # stays continuous while its rate morphs between modes.
        self._pulse_phase = (self._pulse_phase + 2 * math.pi * self.pulse_hz * dt) % (2 * math.pi)

        # Ornstein–Uhlenbeck processes give the meters organic fluctuations.
        theta, sigma = 1.6, 9.0
        self._activity_noise += (-theta * self._activity_noise * dt
                                 + sigma * math.sqrt(dt) * self._rng.standard_normal())
        self._emotion_noise += (-1.2 * self._emotion_noise * dt
                                + 0.12 * math.sqrt(dt) * self._rng.standard_normal(len(EMOTION_AXES)))

    # ------------------------------------------------------------------ derived
    @property
    def pulse_hz(self) -> float:
        return float(self.weights @ self._pulse_hz)

    @property
    def dominant_index(self) -> int:
        return int(np.argmax(self.weights))

    @property
    def progress(self) -> float:
        start = self.weights[self.target_index]
        tgt = self._target_vector(self.target_index)[self.target_index]
        return float(np.clip(start / tgt, 0.0, 1.0))

    def snapshot(self, paused: bool = False) -> BrainSnapshot:
        w = self.weights
        arousal = float(w @ self._arousal)
        activity = float(np.clip(arousal * 100.0 + 4.0 + self._activity_noise, 1.0, 99.5))
        emotions = np.clip(w @ self._emotions + self._emotion_noise, 0.0, 1.0)
        pulse = 0.5 + 0.5 * math.sin(self._pulse_phase)
        return BrainSnapshot(
            time=self.time,
            weights=w.copy(),
            target_index=self.target_index,
            dominant_index=self.dominant_index,
            progress=self.progress,
            primary=tuple(w @ self._primary),
            secondary=tuple(w @ self._secondary),
            speed=float(w @ self._speed),
            pulse_hz=self.pulse_hz,
            pulse=pulse,
            peak_hz=float(math.exp(w @ self._log_peak)),
            particle_size=float(w @ self._psize),
            particle_density=float(w @ self._pdens),
            glow=float(w @ self._glow),
            arousal=arousal,
            activity=activity,
            emotions=emotions,
            paused=paused,
        )
