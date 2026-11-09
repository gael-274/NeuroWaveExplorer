"""
Center panel: holographic brain (2D/3D), telemetry meters, EEG waveform,
frequency spectrum and oscilloscope.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QHBoxLayout, QStackedWidget, QVBoxLayout, QWidget

from app.models.analysis import SpectrumResult
from app.models.brain_state import BrainSnapshot
from app.ui.widgets import GlassCard
from app.visualization import brain3d
from app.visualization.brain_widget import BrainWidget
from app.visualization.eeg_plot import EEGPlot
from app.visualization.meters import ActivityGauge, EnergyField, SignalStrength
from app.visualization.oscilloscope import Oscilloscope
from app.visualization.spectrum import SpectrumAnalyzer

log = logging.getLogger("neurowave.ui")


class CenterPanel(QWidget):
    def __init__(self, fs: int, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        # --- top row: brain + meters
        top = QHBoxLayout()
        top.setSpacing(10)
        self.brain_card = GlassCard("Neural Activity · Holographic Brain")
        self.brain_stack = QStackedWidget()
        self.brain = BrainWidget()
        self.brain_stack.addWidget(self.brain)
        self.brain3d: Optional[QWidget] = None
        self.brain_card.body.addWidget(self.brain_stack)
        top.addWidget(self.brain_card, 1)

        meters = QVBoxLayout()
        meters.setSpacing(10)
        self.activity_card = GlassCard("Brain Activity")
        self.gauge = ActivityGauge()
        self.activity_card.body.addWidget(self.gauge)
        self.signal_card = GlassCard("Signal Strength")
        self.signal = SignalStrength()
        self.signal_card.body.addWidget(self.signal)
        self.energy_card = GlassCard("Energy Field")
        self.energy = EnergyField()
        self.energy_card.body.addWidget(self.energy)
        meters.addWidget(self.activity_card, 3)
        meters.addWidget(self.signal_card, 2)
        meters.addWidget(self.energy_card, 2)
        meter_host = QWidget()
        meter_host.setLayout(meters)
        meter_host.setFixedWidth(240)
        top.addWidget(meter_host)
        root.addLayout(top, 5)

        # --- EEG
        self.eeg_card = GlassCard("EEG Signal · Real-Time (simulated Cz)")
        self.eeg = EEGPlot(fs)
        self.eeg_card.body.addWidget(self.eeg)
        root.addWidget(self.eeg_card, 3)

        # --- bottom row
        bottom = QHBoxLayout()
        bottom.setSpacing(10)
        self.spectrum_card = GlassCard("Frequency Spectrum Analyzer")
        self.spectrum = SpectrumAnalyzer()
        self.spectrum_card.body.addWidget(self.spectrum)
        self.scope_card = GlassCard("Oscilloscope")
        self.scope = Oscilloscope(fs)
        self.scope_card.body.addWidget(self.scope)
        bottom.addWidget(self.spectrum_card, 3)
        bottom.addWidget(self.scope_card, 2)
        root.addLayout(bottom, 3)

        self._cards = [self.brain_card, self.activity_card, self.signal_card, self.energy_card,
                       self.eeg_card, self.spectrum_card, self.scope_card]
        self.dominant_hz = 0.0

    # ------------------------------------------------------------------ 3D toggle
    @property
    def is_3d(self) -> bool:
        return self.brain3d is not None and self.brain_stack.currentWidget() is self.brain3d

    def toggle_3d(self) -> tuple[bool, str]:
        """Switch between the QPainter hologram and the OpenGL model."""
        if self.is_3d:
            self.brain_stack.setCurrentWidget(self.brain)
            return False, "2D holographic brain"
        if not brain3d.GL_AVAILABLE:
            return False, f"OpenGL unavailable ({brain3d.GL_ERROR or 'PyOpenGL missing'})"
        if self.brain3d is None:
            try:
                self.brain3d = brain3d.Brain3DView()
                self.brain_stack.addWidget(self.brain3d)
            except Exception as exc:  # pragma: no cover - GPU/driver dependent
                log.warning("3D view failed: %s", exc)
                self.brain3d = None
                return False, f"3D view failed: {exc}"
        self.brain_stack.setCurrentWidget(self.brain3d)
        return True, "3D OpenGL brain"

    # ------------------------------------------------------------------ updates
    def set_spectrum(self, res: SpectrumResult, dominant_index: int) -> None:
        self.spectrum.set_spectrum(res)
        self.signal.set_measurement(res.rms_uv, res.relative_power, dominant_index)
        self.dominant_hz = res.dominant_hz

    def advance(self, dt: float, snap: BrainSnapshot, signal: np.ndarray) -> None:
        if self.is_3d:
            self.brain3d.advance(dt, snap)
        else:
            self.brain.advance(dt, snap)
        self.gauge.advance(dt, snap)
        self.signal.advance(dt, snap)
        self.energy.advance(dt, snap)
        if dt > 0 or snap.paused:
            self.eeg.advance(signal, snap, self.dominant_hz)
        self.spectrum.advance(dt, snap)
        self.scope.advance(dt, signal, snap, self.dominant_hz)
        for card in self._cards:
            card.set_accent(snap.secondary)
