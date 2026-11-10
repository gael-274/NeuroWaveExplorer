"""
Left panel: branding, brainwave selection, current state indicator,
keyboard shortcut guide, wave history and the live state log.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPen, QRadialGradient, QLinearGradient
from PyQt6.QtWidgets import (QFrame, QGridLayout, QLabel, QListWidget, QListWidgetItem, QScrollArea,
                             QSizePolicy, QTabWidget, QVBoxLayout, QWidget)

from app.models.brain_state import BrainSnapshot
from app.models.brainwave import WAVES
from app.models.session import SessionRecorder, WaveEvent
from app.ui import theme
from app.ui.widgets import AnimatedBar, FlexHeight, GlassCard, GradientTitle, WaveButton, WrapLabel


def _scrolling(page: QWidget) -> QScrollArea:
    """Wrap a console page so a short window scrolls it instead of crushing its rows."""
    area = QScrollArea()
    area.setWidget(page)
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.Shape.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    area.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    area.setMinimumHeight(48)  # about two rows
    return area

SHORTCUTS = (
    ("1 – 5", "Delta · Theta · Alpha · Beta · Gamma"),
    ("Space", "Pause / resume"),
    ("R", "Reset session"),
    ("F", "Toggle fullscreen"),
    ("Esc", "Exit fullscreen / VR"),
    ("D", "2D holographic ⇄ 3D OpenGL brain"),
    ("B", "Binaural beats on/off"),
    ("N", "Voice narration on/off"),
    ("V", "VR stereo mode"),
    ("M", "Move to next monitor"),
    ("S", "Export screenshot"),
    ("C", "Save session CSV"),
    ("P", "Performance mode on/off"),
)


class StateIndicator(FlexHeight, QWidget):
    """Large animated readout of the active brainwave state."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.set_flex_height(118, 110)  # the sync line ends at y = 110
        self._snap: Optional[BrainSnapshot] = None
        self._elapsed = 0.0
        self._phase = 0.0

    def advance(self, dt: float, snap: BrainSnapshot, elapsed: float) -> None:
        self._snap, self._elapsed = snap, elapsed
        self._phase += dt * snap.pulse_hz * 2 * math.pi
        self.update()

    def paintEvent(self, _e) -> None:
        if self._snap is None:
            return
        snap = self._snap
        wave = snap.target
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = self.width()
        prim, sec = snap.primary, snap.secondary

        # Pulsing orb with symbol
        c = QPointF(40, 44)
        r = 30 + 3 * snap.pulse
        g = QRadialGradient(c, r * 1.6)
        g.setColorAt(0, theme.qcolor(theme.lighten(sec, 0.35), 240))
        g.setColorAt(0.55, theme.qcolor(prim, 160))
        g.setColorAt(1, theme.qcolor(prim, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(g)
        p.drawEllipse(c, r * 1.6, r * 1.6)
        p.setPen(QPen(theme.qcolor(theme.lighten(sec, 0.5), 200), 1.4))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(c, r, r)
        p.setPen(QColor(255, 255, 255))
        p.setFont(theme.ui_font(24, QFont.Weight.Bold))
        p.drawText(QRectF(c.x() - 30, c.y() - 26, 60, 52), Qt.AlignmentFlag.AlignCenter, wave.symbol)

        x = 88
        p.setPen(theme.TEXT)
        p.setFont(theme.ui_font(15, QFont.Weight.Black))
        p.drawText(QRectF(x, 8, w - x, 26), Qt.AlignmentFlag.AlignLeft, f"{wave.name.upper()} WAVES")
        p.setFont(theme.mono_font(8.5))
        p.setPen(theme.qcolor(theme.lighten(sec, 0.3)))
        p.drawText(QRectF(x, 34, w - x, 16), Qt.AlignmentFlag.AlignLeft,
                   f"{wave.range_label}  ·  ≈{snap.peak_hz:4.1f} Hz")
        p.setPen(theme.TEXT_DIM)
        p.setFont(theme.ui_font(8.5))
        p.drawText(QRectF(x, 52, w - x, 16), Qt.AlignmentFlag.AlignLeft, " · ".join(wave.meanings[:2]))

        # Transition progress
        bar = QRectF(10, 84, w - 20, 6)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 255, 255, 20))
        p.drawRoundedRect(bar, 3, 3)
        grad = QLinearGradient(bar.topLeft(), bar.topRight())
        grad.setColorAt(0, theme.qcolor(prim))
        grad.setColorAt(1, theme.qcolor(theme.lighten(sec, 0.3)))
        p.setBrush(grad)
        p.drawRoundedRect(QRectF(bar.left(), bar.top(), bar.width() * snap.progress, bar.height()), 3, 3)
        p.setFont(theme.mono_font(7.5))
        p.setPen(theme.TEXT_DIM)
        status = "PAUSED" if snap.paused else ("LOCKED" if snap.progress > 0.98 else "TRANSITIONING")
        p.drawText(QRectF(10, 94, w - 20, 16), Qt.AlignmentFlag.AlignLeft,
                   f"STATE SYNC {snap.progress * 100:3.0f}%  {status}")
        p.drawText(QRectF(10, 94, w - 20, 16), Qt.AlignmentFlag.AlignRight,
                   f"⏱ {SessionRecorder.format_elapsed(self._elapsed)}")
        p.end()


class LeftPanel(QWidget):
    wave_selected = pyqtSignal(int)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        self.title = GradientTitle("NeuroWave Explorer", "Brainwave Visualization Simulator")
        layout.addWidget(self.title)
        disclaimer = WrapLabel("Educational simulation driven by keyboard input — "
                               "it does not read or measure real brain signals.")
        disclaimer.setObjectName("Faint")
        layout.addWidget(disclaimer)

        # --- selection
        self.selection_card = GlassCard("Brainwave Selection")
        self.buttons: List[WaveButton] = []
        for wave in WAVES:
            btn = WaveButton(wave)
            btn.clicked.connect(self.wave_selected.emit)
            self.selection_card.body.addWidget(btn)
            self.buttons.append(btn)
        layout.addWidget(self.selection_card)

        # --- current state
        self.state_card = GlassCard("Current State")
        self.indicator = StateIndicator()
        self.state_card.body.addWidget(self.indicator)
        layout.addWidget(self.state_card)

        # --- tabs: shortcuts / history / log
        self.session_card = GlassCard("Session Console")
        tabs = QTabWidget()
        tabs.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        tabs.tabBar().setFocusPolicy(Qt.FocusPolicy.NoFocus)
        tabs.addTab(_scrolling(self._build_shortcuts()), "KEYS")
        tabs.addTab(_scrolling(self._build_history()), "HISTORY")
        self.log_list = QListWidget()
        self.log_list.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.log_list.setFont(theme.mono_font(7.5))
        self.log_list.setMinimumHeight(48)  # match the scrolling pages; tabs take the tallest minimum
        tabs.addTab(self.log_list, "LOG")
        self.session_card.body.addWidget(tabs)
        layout.addWidget(self.session_card, 1)

        self._cards = [self.selection_card, self.state_card, self.session_card]

    def _build_shortcuts(self) -> QWidget:
        page = QWidget()
        grid = QGridLayout(page)
        grid.setContentsMargins(2, 8, 2, 2)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(4)
        for row, (key, desc) in enumerate(SHORTCUTS):
            k = QLabel(key)
            k.setAlignment(Qt.AlignmentFlag.AlignCenter)
            k.setFont(theme.mono_font(8, QFont.Weight.Bold))
            k.setStyleSheet("QLabel { background: rgba(0,0,0,90); border: 1px solid rgba(120,200,255,80);"
                            " border-radius: 4px; padding: 1px 6px; color: #DEECFF; }")
            d = QLabel(desc)
            d.setObjectName("Dim")
            d.setFont(theme.ui_font(8.5))
            # Width comes from the panel, not the text: keeps the page as wide as its scroll view.
            d.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            grid.addWidget(k, row, 0)
            grid.addWidget(d, row, 1)
        grid.setColumnStretch(1, 1)
        grid.setRowStretch(len(SHORTCUTS), 1)
        return page

    def _build_history(self) -> QWidget:
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(2, 8, 2, 2)
        v.setSpacing(4)
        lbl = QLabel("TIME IN STATE")
        lbl.setObjectName("SectionTitle")
        v.addWidget(lbl)
        self.state_bars: Dict[str, AnimatedBar] = {}
        for wave in WAVES:
            bar = AnimatedBar(f"{wave.symbol} {wave.name}")
            bar.set_target(0, wave.primary_rgb, wave.secondary_rgb)
            self.state_bars[wave.name] = bar
            v.addWidget(bar)
        lbl2 = QLabel("TRANSITIONS")
        lbl2.setObjectName("SectionTitle")
        v.addWidget(lbl2)
        self.history_list = QListWidget()
        self.history_list.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.history_list.setFont(theme.mono_font(8))
        v.addWidget(self.history_list, 1)
        return page

    # ------------------------------------------------------------------ updates
    def set_active(self, index: int) -> None:
        for btn in self.buttons:
            btn.set_active(btn.wave.index == index)

    def add_history(self, event: WaveEvent) -> None:
        text = (f"{SessionRecorder.format_elapsed(event.elapsed)}  "
                f"{event.from_wave:>5} → {event.to_wave}")
        if event.note:
            text += f"  ({event.note})"
        item = QListWidgetItem(text)
        wave = next((w for w in WAVES if w.name == event.to_wave), None)
        if wave:
            item.setForeground(theme.qcolor(theme.lighten(wave.secondary_rgb, 0.3)))
        self.history_list.insertItem(0, item)
        while self.history_list.count() > 200:
            self.history_list.takeItem(self.history_list.count() - 1)

    def clear_history(self) -> None:
        self.history_list.clear()

    def add_log(self, text: str, level: int) -> None:
        item = QListWidgetItem(text)
        if level >= 30:
            item.setForeground(QColor(255, 190, 90))
        else:
            item.setForeground(theme.TEXT_DIM)
        self.log_list.insertItem(0, item)
        while self.log_list.count() > 300:
            self.log_list.takeItem(self.log_list.count() - 1)

    def set_time_in_state(self, data: Dict[str, float]) -> None:
        total = max(1e-6, sum(data.values()))
        for name, bar in self.state_bars.items():
            bar.set_target(data.get(name, 0.0) / total)

    def advance(self, dt: float, snap: BrainSnapshot, elapsed: float) -> None:
        self.title.advance(dt, snap.primary, snap.secondary)
        self.indicator.advance(dt, snap, elapsed)
        for btn in self.buttons:
            btn.advance(dt)
        for bar in self.state_bars.values():
            bar.advance(dt)
        for card in self._cards:
            card.set_accent(snap.secondary)
