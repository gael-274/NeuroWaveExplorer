"""
Synthetic EEG signal generator.

Produces a continuous, phase-coherent pseudo-EEG trace from a band mixture
vector.  Each band is modelled by a small bank of oscillators whose
frequencies random-walk inside the band, with slow amplitude envelopes
(waxing/waning "spindles") and an underlying 1/f (pink) noise floor.  The
result has the qualitative look and spectral shape of real scalp EEG while
being entirely simulated – no hardware is involved.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as sps

from app.models.brainwave import WAVES

OSCILLATORS_PER_BAND = 3


class EEGSignalGenerator:
    """Real-time pseudo-EEG synthesiser with an internal rolling buffer."""

    def __init__(self, fs: int = 256, buffer_seconds: float = 10.0,
                 noise_uv: float = 3.5, seed: int | None = None) -> None:
        self.fs = int(fs)
        self.noise_uv = noise_uv
        self._rng = np.random.default_rng(seed)
        self._buffer = np.zeros(int(self.fs * buffer_seconds))
        self._low = np.array([w.low_hz for w in WAVES])[:, None]
        self._high = np.array([w.high_hz for w in WAVES])[:, None]
        self._amp = np.array([w.amplitude_uv for w in WAVES])[:, None]
        # Pink-noise shaping filter (Paul Kellet's economical approximation).
        self._pink_b = np.array([0.049922035, -0.095993537, 0.050612699, -0.004408786])
        self._pink_a = np.array([1.0, -2.494956002, 2.017265875, -0.522189400])
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        n_b, k = len(WAVES), OSCILLATORS_PER_BAND
        rng = self._rng
        # Oscillator frequencies cluster around each band's peak.
        peaks = np.array([w.peak_hz for w in WAVES])[:, None]
        spread = (self._high - self._low) * 0.25
        self._freq = np.clip(peaks + rng.normal(0, 1, (n_b, k)) * spread, self._low, self._high)
        self._phase = rng.uniform(0, 2 * np.pi, (n_b, k))
        self._osc_gain = rng.uniform(0.55, 1.0, (n_b, k))
        self._osc_gain /= self._osc_gain.sum(axis=1, keepdims=True)
        self._env_phase = rng.uniform(0, 2 * np.pi, (n_b, 1))
        self._env_rate = rng.uniform(0.12, 0.35, (n_b, 1))
        self._pink_zi = sps.lfilter_zi(self._pink_b, self._pink_a) * 0.0
        self._acc = 0.0
        self._buffer[:] = 0.0
        self.total_samples = 0

    # ------------------------------------------------------------------ synthesis
    def synthesize(self, n: int, weights: np.ndarray) -> np.ndarray:
        """Generate ``n`` new samples for the given band mixture (µV)."""
        if n <= 0:
            return np.empty(0)
        fs = self.fs
        rng = self._rng
        dt_block = n / fs

        # Random-walk oscillator frequencies (bounded inside their band).
        width = self._high - self._low
        self._freq += rng.normal(0, 1, self._freq.shape) * width * 0.04 * np.sqrt(dt_block)
        self._freq = np.clip(self._freq, self._low, self._high)

        t = np.arange(1, n + 1) / fs                                  # (n,)
        phase = self._phase[..., None] + 2 * np.pi * self._freq[..., None] * t   # (b,k,n)
        osc = (np.sin(phase) * self._osc_gain[..., None]).sum(axis=1)          # (b,n)
        self._phase = (phase[..., -1]) % (2 * np.pi)

        env_phase = self._env_phase + 2 * np.pi * self._env_rate * t           # (b,n)
        envelope = 0.75 + 0.25 * np.sin(env_phase)
        self._env_phase = env_phase[:, -1:] % (2 * np.pi)

        # Mixture weights are raised to a power so the dominant band clearly dominates.
        gains = (np.asarray(weights, dtype=float)[:, None] ** 1.15) * self._amp * 1.8
        bands = (osc * envelope * gains).sum(axis=0)

        white = rng.standard_normal(n)
        pink, self._pink_zi = sps.lfilter(self._pink_b, self._pink_a, white, zi=self._pink_zi)
        noise = pink * self.noise_uv * 4.0 + white * self.noise_uv * 0.25
        return bands + noise

    def step(self, dt: float, weights: np.ndarray) -> np.ndarray:
        """Advance real time by ``dt`` and append the new samples to the buffer."""
        exact = dt * self.fs + self._acc
        n = int(exact)
        self._acc = exact - n
        samples = self.synthesize(n, weights)
        if n:
            n_buf = len(self._buffer)
            if n >= n_buf:
                self._buffer[:] = samples[-n_buf:]
            else:
                self._buffer[:-n] = self._buffer[n:]
                self._buffer[-n:] = samples
            self.total_samples += n
        return samples

    def window(self, seconds: float) -> np.ndarray:
        """Return (a view of) the most recent ``seconds`` of signal."""
        n = min(len(self._buffer), int(seconds * self.fs))
        return self._buffer[-n:]

    @property
    def buffer_seconds(self) -> float:
        return len(self._buffer) / self.fs
