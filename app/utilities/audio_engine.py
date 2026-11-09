"""
Binaural beat synthesiser.

A binaural beat is created by playing two pure tones of slightly different
frequency to each ear – e.g. 200 Hz left and 210 Hz right.  The brain
perceives a "beat" at the 10 Hz difference.  The engine sets the beat
frequency to the currently simulated brainwave frequency and glides smoothly
when the state changes.  Headphones are required for the binaural effect.

Audio output uses the optional ``sounddevice`` package (PortAudio).  When it
is unavailable the engine reports ``available = False`` and the rest of the
application keeps working silently.
"""

from __future__ import annotations

import logging
import threading

import numpy as np

log = logging.getLogger("neurowave.audio")

try:  # pragma: no cover - depends on host audio stack
    import sounddevice as _sd
    _IMPORT_ERROR = None
except Exception as exc:  # ImportError or OSError when PortAudio is missing
    _sd = None
    _IMPORT_ERROR = str(exc)


class BinauralEngine:
    """Real-time stereo tone generator running in the PortAudio callback thread."""

    def __init__(self, sample_rate: int = 44100, carrier_hz: float = 200.0) -> None:
        self.sample_rate = sample_rate
        self.carrier_hz = carrier_hz
        self.volume = 0.25
        self._beat_target = 10.0
        self._beat = 10.0
        self._gain = 0.0            # current (ramped) gain
        self._enabled = False
        self._phase_l = 0.0
        self._phase_r = 0.0
        self._lfo_phase = 0.0
        self._stream = None
        self._lock = threading.Lock()
        self.error: str | None = _IMPORT_ERROR

    # ------------------------------------------------------------------ status
    @property
    def available(self) -> bool:
        """``True`` when an audio backend is importable (a device may still fail to open)."""
        return _sd is not None

    @property
    def enabled(self) -> bool:
        return self._enabled

    # ------------------------------------------------------------------ control
    def set_beat_frequency(self, hz: float) -> None:
        # Very high beat frequencies are not perceived binaurally; cap at 45 Hz.
        self._beat_target = float(np.clip(hz, 0.5, 45.0))

    def set_volume(self, volume: float) -> None:
        self.volume = float(np.clip(volume, 0.0, 1.0))

    def set_enabled(self, enabled: bool) -> bool:
        """Enable/disable output. Returns the resulting enabled state."""
        if enabled and not self._ensure_stream():
            self._enabled = False
            return False
        self._enabled = enabled
        log.info("Binaural beats %s", "enabled" if enabled else "disabled")
        return self._enabled

    def _ensure_stream(self) -> bool:
        if _sd is None:
            log.warning("Audio unavailable: %s", self.error)
            return False
        with self._lock:
            if self._stream is not None:
                return True
            try:
                self._stream = _sd.OutputStream(samplerate=self.sample_rate, channels=2,
                                                dtype="float32", blocksize=1024,
                                                callback=self._callback)
                self._stream.start()
                self.error = None
                return True
            except Exception as exc:  # pragma: no cover - hardware dependent
                self.error = str(exc)
                self._stream = None
                log.warning("Could not open audio output: %s", exc)
                return False

    def close(self) -> None:
        with self._lock:
            if self._stream is not None:
                try:
                    self._stream.stop()
                    self._stream.close()
                except Exception:  # pragma: no cover
                    pass
                self._stream = None

    # ------------------------------------------------------------------ DSP
    def _callback(self, outdata, frames, _time, status) -> None:  # pragma: no cover - realtime
        if status:
            log.debug("Audio status: %s", status)
        sr = self.sample_rate
        # Glide the beat and gain over the block to avoid clicks.
        beat_end = self._beat + (self._beat_target - self._beat) * min(1.0, frames / (sr * 0.8))
        beats = np.linspace(self._beat, beat_end, frames, endpoint=False)
        self._beat = beat_end
        target_gain = self.volume if self._enabled else 0.0
        gain_end = self._gain + (target_gain - self._gain) * min(1.0, frames / (sr * 0.25))
        gains = np.linspace(self._gain, gain_end, frames, endpoint=False)
        self._gain = gain_end

        inc_l = 2 * np.pi * self.carrier_hz / sr
        inc_r = 2 * np.pi * (self.carrier_hz + beats) / sr
        phase_l = self._phase_l + inc_l * np.arange(1, frames + 1)
        phase_r = self._phase_r + np.cumsum(inc_r)
        self._phase_l = float(phase_l[-1] % (2 * np.pi))
        self._phase_r = float(phase_r[-1] % (2 * np.pi))

        # A gentle, slow amplitude "breathing" makes long listening more pleasant.
        lfo = self._lfo_phase + 2 * np.pi * 0.08 * np.arange(1, frames + 1) / sr
        self._lfo_phase = float(lfo[-1] % (2 * np.pi))
        breath = 0.85 + 0.15 * np.sin(lfo)

        left = np.sin(phase_l) * gains * breath
        right = np.sin(phase_r) * gains * breath
        outdata[:, 0] = left.astype(np.float32)
        outdata[:, 1] = right.astype(np.float32)
