"""
Spectral analysis of the simulated EEG signal (SciPy based).

Provides power spectral density estimation (Welch's method), absolute and
relative band power, a 1/f-compensated dominant frequency estimate, signal
RMS, and band-pass filters used for the "isolated band" overlay on the EEG
plot.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import numpy as np
from scipy import signal as sps

from app.models.brainwave import WAVES


@dataclass
class SpectrumResult:
    freqs: np.ndarray
    psd: np.ndarray                     # µV²/Hz
    band_power: np.ndarray              # absolute power per band (µV²)
    relative_power: np.ndarray          # sums to 1
    dominant_hz: float
    rms_uv: float
    extras: Dict[str, float] = field(default_factory=dict)


class SpectralAnalyzer:
    """Stateless helpers plus cached filter designs for a fixed sample rate."""

    def __init__(self, fs: int = 256, nperseg: int = 512) -> None:
        self.fs = fs
        self.nperseg = nperseg
        self._bands = [(w.low_hz, min(w.high_hz, fs / 2 - 1)) for w in WAVES]
        # Fourth-order Butterworth band-pass filters in second-order sections.
        self._sos = [sps.butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos")
                     for lo, hi in self._bands]

    def analyze(self, x: np.ndarray) -> SpectrumResult:
        x = np.asarray(x, dtype=float)
        nperseg = min(self.nperseg, len(x))
        if nperseg < 16:
            freqs = np.linspace(0, self.fs / 2, 9)
            zeros = np.zeros(len(WAVES))
            return SpectrumResult(freqs, np.zeros_like(freqs), zeros, zeros + 0.2, 0.0, 0.0)
        freqs, psd = sps.welch(x, fs=self.fs, nperseg=nperseg, noverlap=nperseg * 3 // 4,
                               window="hann", detrend="constant")
        band_power = np.empty(len(WAVES))
        df = freqs[1] - freqs[0]
        for i, (lo, hi) in enumerate(self._bands):
            mask = (freqs >= lo) & (freqs < hi)
            band_power[i] = psd[mask].sum() * df if mask.any() else 0.0
        total = band_power.sum()
        relative = band_power / total if total > 0 else np.full(len(WAVES), 1 / len(WAVES))

        # Dominant frequency: maximise f·PSD (compensates the natural 1/f slope).
        valid = (freqs >= 0.5) & (freqs <= 100)
        weighted = psd[valid] * freqs[valid]
        dominant = float(freqs[valid][np.argmax(weighted)]) if weighted.size else 0.0
        rms = float(np.sqrt(np.mean((x - x.mean()) ** 2)))
        return SpectrumResult(freqs, psd, band_power, relative, dominant, rms)

    def bandpass(self, x: np.ndarray, band_index: int) -> np.ndarray:
        """Zero-phase band-pass of ``x`` for band ``band_index``."""
        if len(x) < 64:
            return np.zeros_like(x)
        return sps.sosfiltfilt(self._sos[band_index], x)

    @staticmethod
    def log_features(band_power: np.ndarray) -> np.ndarray:
        """Log band powers – the feature vector used by the cognitive model."""
        return np.log10(np.asarray(band_power) + 1e-6)
