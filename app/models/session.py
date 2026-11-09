"""
Session recording – wave history, state logging and CSV export.
"""

from __future__ import annotations

import csv
import logging
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from app.models.brainwave import EMOTION_AXES, WAVES

log = logging.getLogger("neurowave.session")


@dataclass(frozen=True)
class WaveEvent:
    """A user-initiated (or system) change of brainwave state."""

    timestamp: datetime
    elapsed: float
    from_wave: str
    to_wave: str
    note: str = ""


@dataclass(frozen=True)
class SessionSample:
    """One periodic measurement row written to the session CSV."""

    timestamp: datetime
    elapsed: float
    target_wave: str
    dominant_wave: str
    dominant_hz: float
    weights: Tuple[float, ...]
    relative_power: Tuple[float, ...]
    activity: float
    signal_rms: float
    cognitive_state: str
    cognitive_confidence: float
    emotions: Tuple[float, ...]


class SessionRecorder:
    """Accumulates the history of a session and serialises it to CSV."""

    SAMPLE_INTERVAL = 0.25  # seconds (4 Hz)
    MAX_SAMPLES = 4 * 60 * 60 * 3  # three hours at 4 Hz

    def __init__(self) -> None:
        self.events: List[WaveEvent] = []
        self.samples: Deque[SessionSample] = deque(maxlen=self.MAX_SAMPLES)
        self.reset(announce=False)

    # ------------------------------------------------------------------ lifecycle
    def reset(self, initial_wave: Optional[str] = None, announce: bool = True) -> None:
        self.started_at = datetime.now()
        self.elapsed = 0.0
        self._since_sample = self.SAMPLE_INTERVAL
        self.events.clear()
        self.samples.clear()
        self.time_in_state: Dict[str, float] = {w.name: 0.0 for w in WAVES}
        self.current_wave = initial_wave or WAVES[2].name
        if announce:
            self.record_event("—", self.current_wave, note="session start")

    def tick(self, dt: float, current_wave: str) -> bool:
        """Advance the session clock. Returns ``True`` when a sample is due."""
        self.elapsed += dt
        self.time_in_state[current_wave] = self.time_in_state.get(current_wave, 0.0) + dt
        self._since_sample += dt
        if self._since_sample >= self.SAMPLE_INTERVAL:
            self._since_sample = 0.0
            return True
        return False

    # ------------------------------------------------------------------ recording
    def record_event(self, from_wave: str, to_wave: str, note: str = "") -> WaveEvent:
        event = WaveEvent(datetime.now(), self.elapsed, from_wave, to_wave, note)
        self.events.append(event)
        self.current_wave = to_wave
        log.info("Wave state %s → %s at %s %s", from_wave, to_wave,
                 self.format_elapsed(self.elapsed), f"({note})" if note else "")
        return event

    def record_sample(self, *, target_wave: str, dominant_wave: str, dominant_hz: float,
                      weights: np.ndarray, relative_power: np.ndarray, activity: float,
                      signal_rms: float, cognitive_state: str, cognitive_confidence: float,
                      emotions: np.ndarray) -> None:
        self.samples.append(SessionSample(
            timestamp=datetime.now(),
            elapsed=self.elapsed,
            target_wave=target_wave,
            dominant_wave=dominant_wave,
            dominant_hz=dominant_hz,
            weights=tuple(float(v) for v in weights),
            relative_power=tuple(float(v) for v in relative_power),
            activity=activity,
            signal_rms=signal_rms,
            cognitive_state=cognitive_state,
            cognitive_confidence=cognitive_confidence,
            emotions=tuple(float(v) for v in emotions),
        ))

    # ------------------------------------------------------------------ export
    def export_csv(self, path: Path) -> Tuple[Path, Path]:
        """Write samples to ``path`` and the event log to ``<stem>_events.csv``."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        names = [w.name for w in WAVES]
        header = (["timestamp", "elapsed_s", "target_wave", "dominant_wave", "dominant_hz"]
                  + [f"weight_{n.lower()}" for n in names]
                  + [f"rel_power_{n.lower()}" for n in names]
                  + ["activity_pct", "signal_rms_uv", "cognitive_state", "cognitive_confidence"]
                  + [f"emotion_{e.lower()}" for e in EMOTION_AXES])
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(header)
            for s in self.samples:
                writer.writerow([s.timestamp.isoformat(timespec="milliseconds"), f"{s.elapsed:.3f}",
                                 s.target_wave, s.dominant_wave, f"{s.dominant_hz:.2f}",
                                 *[f"{v:.4f}" for v in s.weights],
                                 *[f"{v:.4f}" for v in s.relative_power],
                                 f"{s.activity:.1f}", f"{s.signal_rms:.2f}",
                                 s.cognitive_state, f"{s.cognitive_confidence:.3f}",
                                 *[f"{v:.3f}" for v in s.emotions]])
        events_path = path.with_name(f"{path.stem}_events.csv")
        with events_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["timestamp", "elapsed_s", "from_wave", "to_wave", "note"])
            for e in self.events:
                writer.writerow([e.timestamp.isoformat(timespec="milliseconds"), f"{e.elapsed:.3f}",
                                 e.from_wave, e.to_wave, e.note])
            writer.writerow([])
            writer.writerow(["time_in_state_summary"])
            for name, secs in self.time_in_state.items():
                writer.writerow([name, f"{secs:.1f}"])
        log.info("Session exported: %s (%d samples, %d events)", path, len(self.samples), len(self.events))
        return path, events_path

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def format_elapsed(seconds: float) -> str:
        seconds = int(seconds)
        h, rem = divmod(seconds, 3600)
        m, s = divmod(rem, 60)
        return f"{h:02d}:{m:02d}:{s:02d}"
