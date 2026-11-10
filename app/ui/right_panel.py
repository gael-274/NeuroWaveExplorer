"""
Right panel: scientific explanation, emotional state and AI cognitive state.
"""

from __future__ import annotations

import html
from typing import Dict, Optional

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QTextBrowser, QVBoxLayout, QWidget

from app.models.brain_state import BrainSnapshot
from app.models.brainwave import EMOTION_AXES, WaveState
from app.models.cognitive_predictor import STATE_LABELS, Prediction
from app.ui.widgets import AnimatedBar, GlassCard, WrapLabel


def wave_html(wave: WaveState) -> str:
    """Rich-text explanation of a brainwave state for the science panel."""
    accent = wave.secondary_hex
    examples = "".join(f"<li>{html.escape(e)}</li>" for e in wave.examples)
    meanings = " · ".join(html.escape(m) for m in wave.meanings)
    effects = " · ".join(html.escape(m) for m in wave.visual_effects)

    def section(title: str, body: str) -> str:
        return (f"<p style='margin:10px 0 2px 0; color:{accent}; font-size:8pt; font-weight:700;"
                f" letter-spacing:2px;'>{title.upper()}</p>"
                f"<div style='color:#C9DBF5; line-height:135%;'>{body}</div>")

    return (
        f"<div style='font-size:9.5pt;'>"
        f"<span style='font-size:20pt; font-weight:900; color:{accent};'>{wave.symbol}</span>"
        f"<span style='font-size:15pt; font-weight:800; color:#FFFFFF;'>&nbsp;{wave.name} Waves</span><br>"
        f"<span style='font-family:Consolas, monospace; color:#8298BA;'>{wave.range_label} · "
        f"typical peak ≈ {wave.peak_hz:g} Hz · ~{wave.amplitude_uv:g} µV (sim.)</span>"
        + section("Frequency range", f"{wave.range_label}")
        + section("Primary function", html.escape(wave.primary_function))
        + section("Associated mental state", html.escape(wave.mental_state) + f"<br><i>{meanings}</i>")
        + section("Real-world examples", f"<ul style='margin:0 0 0 -18px;'>{examples}</ul>")
        + section("Neuroscience explanation", html.escape(wave.neuroscience))
        + section("Visual interpretation", html.escape(wave.visual_interpretation)
                  + f"<br><span style='color:#8298BA;'>Effects: {effects}</span>")
        + "</div>"
    )


class RightPanel(QWidget):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        # --- science
        self.science_card = GlassCard("Scientific Explanation")
        self.browser = QTextBrowser()
        self.browser.setOpenExternalLinks(False)
        self.browser.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.browser.setMinimumHeight(30)  # scrolls; the first lines stay visible on short windows
        self.science_card.body.addWidget(self.browser)
        layout.addWidget(self.science_card, 1)

        # --- emotions
        self.emotion_card = GlassCard("Emotional State")
        self.emotion_bars: Dict[str, AnimatedBar] = {}
        for axis in EMOTION_AXES:
            bar = AnimatedBar(axis)
            self.emotion_bars[axis] = bar
            self.emotion_card.body.addWidget(bar)
        note = WrapLabel("Affective tones commonly associated with this rhythm (simulated).")
        note.setObjectName("Faint")
        self.emotion_card.body.addWidget(note)
        layout.addWidget(self.emotion_card)

        # --- cognition
        self.cognitive_card = GlassCard("Cognitive State · AI Inference")
        self.cog_bars: Dict[str, AnimatedBar] = {}
        for label in STATE_LABELS:
            bar = AnimatedBar(label)
            self.cog_bars[label] = bar
            self.cognitive_card.body.addWidget(bar)
        self.insight = WrapLabel(min_height=48)
        self.insight.setTextFormat(Qt.TextFormat.RichText)
        self.insight.setStyleSheet("QLabel { color: #C9DBF5; font-size: 8.5pt; }")
        self.insight.setText("Training neural network on simulated EEG…")
        self.cognitive_card.body.addWidget(self.insight)
        self.model_info = WrapLabel()
        self.model_info.setObjectName("Faint")
        self.cognitive_card.body.addWidget(self.model_info)
        layout.addWidget(self.cognitive_card)

        self._cards = [self.science_card, self.emotion_card, self.cognitive_card]

    def set_wave(self, wave: WaveState) -> None:
        self.browser.setHtml(wave_html(wave))

    def set_model_info(self, text: str) -> None:
        self.model_info.setText(text)

    def set_prediction(self, pred: Prediction, snap: BrainSnapshot) -> None:
        top = pred.top_label
        probs = dict(pred.ranked)
        for label, bar in self.cog_bars.items():
            bar.set_target(probs.get(label, 0.0), snap.primary, snap.secondary, highlight=(label == top))
        self.insight.setText(pred.insight)

    def advance(self, dt: float, snap: BrainSnapshot) -> None:
        emotions: np.ndarray = snap.emotions
        top = int(np.argmax(emotions))
        for i, axis in enumerate(EMOTION_AXES):
            bar = self.emotion_bars[axis]
            bar.set_target(float(emotions[i]), snap.primary, snap.secondary, highlight=(i == top))
            bar.advance(dt)
        for bar in self.cog_bars.values():
            bar.advance(dt)
        for card in self._cards:
            card.set_accent(snap.secondary)
