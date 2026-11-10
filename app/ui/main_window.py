"""
Main application window and real-time controller.

Owns the simulation models and drives every visual from a single precise
~60 Hz frame clock:

    keyboard / buttons ──► BrainStateEngine (smooth mixture transitions)
                               │
                               ▼
                    EEGSignalGenerator (synthetic signal)
                               │
                 ┌─────────────┼───────────────────────┐
                 ▼             ▼                       ▼
        SpectralAnalyzer   EEG / scope plots     brain, network, meters
        (20 Hz)                │
                 ▼             ▼
      CognitivePredictor   SessionRecorder (4 Hz samples, events, CSV)
      (2 Hz)

Heavy analysis runs at reduced rates; rendering stays on the GUI thread but
is kept light enough to hold 60 FPS on typical hardware.  Model training runs
in a separate process; narration and audio synthesis run on background
threads, so the UI never freezes.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QCloseEvent, QIcon, QKeySequence, QShortcut
from PyQt6.QtWidgets import QHBoxLayout, QMainWindow, QVBoxLayout

from app.models.analysis import SpectralAnalyzer, SpectrumResult
from app.models.brain_state import BrainStateEngine
from app.models.brainwave import WAVES
from app.models.cognitive_predictor import CognitivePredictor
from app.models.session import SessionRecorder
from app.models.signal_generator import EEGSignalGenerator
from app.ui.center_panel import CenterPanel
from app.ui.left_panel import LeftPanel
from app.ui.right_panel import RightPanel
from app.ui.top_bar import TopBar
from app.ui.vr_window import VRWindow
from app.ui.widgets import Toast
from app.utilities import screens
from app.utilities.audio_engine import BinauralEngine
from app.utilities.logger import QtLogBridge
from app.utilities.narrator import Narrator
from app.utilities.paths import ASSETS_DIR, sessions_dir, timestamped
from app.visualization.neural_background import NeuralBackground

log = logging.getLogger("neurowave.app")


class MainWindow(QMainWindow):
    FS = 256
    ANALYSIS_INTERVAL = 0.05     # spectrum / meters (20 Hz)
    PREDICT_INTERVAL = 0.5       # cognitive inference (2 Hz)
    BAND_INTERVAL = 0.1          # isolated-band overlay filter (10 Hz)

    def __init__(self, log_bridge: Optional[QtLogBridge] = None, target_fps: int = 60,
                 enable_audio: bool = True) -> None:
        super().__init__()
        self.setWindowTitle("NeuroWave Explorer — Brainwave Visualization Simulator")
        icon_path = ASSETS_DIR / "icon.svg"
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))
        self._fitted = False
        self._fit_to_screen()

        # ----------------------------------------------------------- models
        self.engine = BrainStateEngine()
        self.generator = EEGSignalGenerator(fs=self.FS)
        self.analyzer = SpectralAnalyzer(fs=self.FS)
        self.session = SessionRecorder()
        self.predictor = CognitivePredictor(fs=self.FS)
        self.predictor.train_async()
        self.audio = BinauralEngine() if enable_audio else None
        self.narrator = Narrator()
        self.narration_on = False
        self.paused = False
        self._spectrum: Optional[SpectrumResult] = None
        self._prediction = None
        self._model_announced = False

        # ----------------------------------------------------------- UI
        self.background = NeuralBackground()
        self.setCentralWidget(self.background)
        outer = QVBoxLayout(self.background)
        outer.setContentsMargins(0, 0, 0, 12)
        outer.setSpacing(10)
        self.top_bar = TopBar()
        outer.addWidget(self.top_bar)
        body = QHBoxLayout()
        body.setContentsMargins(12, 0, 12, 0)
        body.setSpacing(12)
        self.left = LeftPanel()
        self.left.setFixedWidth(318)
        self.center = CenterPanel(self.FS)
        self.right = RightPanel()
        self.right.setFixedWidth(352)
        body.addWidget(self.left)
        body.addWidget(self.center, 1)
        body.addWidget(self.right)
        outer.addLayout(body, 1)
        self.toast = Toast(self.background)
        self.vr_window: Optional[VRWindow] = None

        # ----------------------------------------------------------- wiring
        self.left.wave_selected.connect(self.select_wave)
        self.top_bar.action.connect(self._on_action)
        self.top_bar.volume_changed.connect(self._on_volume)
        self.narrator.caption.connect(self._on_caption)
        if log_bridge is not None:
            log_bridge.message.connect(self.left.add_log)
        if self.audio is None or not self.audio.available:
            self.top_bar.buttons["binaural"].setToolTip(
                "Binaural audio unavailable – install 'sounddevice' and PortAudio")
        self._install_shortcuts()

        self._reset_state()

        # ----------------------------------------------------------- frame clock
        self._last = time.perf_counter()
        # FPS = full-window repaints per second, counted by the backdrop.  Timer ticks
        # over-count: Qt fires overdue timers back to back when painting falls behind.
        self._fps = float(target_fps)
        self._fps_elapsed = 0.0
        self._fps_painted = 0
        # Render quality keeps following the timer-tick rate it was tuned on; on real
        # painted FPS it would cut particles and brain detail on any sub-48 FPS machine.
        self._tick_rate = float(target_fps)
        self._acc_analysis = self._acc_predict = self._acc_band = 0.0
        self._target_fps = target_fps
        self._quality = 1.0
        self._quality_timer = 0.0
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self._tick)
        self.timer.start(max(1, int(1000 / target_fps)))
        log.info("NeuroWave Explorer started (target %d FPS, narration: %s)", target_fps,
                 self.narrator.backend)

    # ================================================================ setup
    def _fit_to_screen(self) -> None:
        """Size the window to ~90 % of its screen's free area and centre it.

        The 1280×800 minimum shrinks to the screen when the screen is smaller.
        Title bar and borders are subtracted once the native frame exists.
        """
        avail = self.screen().availableGeometry()
        frame = self.frameGeometry().size() - self.geometry().size()
        room_w, room_h = avail.width() - frame.width(), avail.height() - frame.height()
        min_w, min_h = min(1280, room_w), min(800, room_h)
        self.setMinimumSize(min_w, min_h)
        self.resize(max(min_w, int(room_w * 0.9)), max(min_h, int(room_h * 0.9)))
        self.move(avail.x() + (avail.width() - self.width() - frame.width()) // 2,
                  avail.y() + (avail.height() - self.height() - frame.height()) // 2)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._fitted:  # first show: the frame size is known now
            self._fitted = True
            self._fit_to_screen()

    def _install_shortcuts(self) -> None:
        def bind(key, slot) -> None:
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(Qt.ShortcutContext.ApplicationShortcut)
            sc.activated.connect(slot)

        for wave in WAVES:
            bind(wave.key, lambda i=wave.index: self.select_wave(i))
        bind(Qt.Key.Key_Space, self.toggle_pause)
        bind(Qt.Key.Key_R, self.reset)
        bind(Qt.Key.Key_F, self.toggle_fullscreen)
        bind(Qt.Key.Key_Escape, self.exit_fullscreen)
        bind(Qt.Key.Key_D, lambda: self._on_action("3d"))
        bind(Qt.Key.Key_B, lambda: self._on_action("binaural"))
        bind(Qt.Key.Key_N, lambda: self._on_action("narrate"))
        bind(Qt.Key.Key_V, lambda: self._on_action("vr"))
        bind(Qt.Key.Key_M, lambda: self._on_action("screen"))
        bind(Qt.Key.Key_S, lambda: self._on_action("screenshot"))
        bind(Qt.Key.Key_C, lambda: self._on_action("csv"))

    def _reset_state(self) -> None:
        """Return every model and visual to the Alpha baseline."""
        self.engine.reset(2)
        self.generator.reset()
        self.predictor.reset()
        self.session.reset(WAVES[2].name)
        self.left.clear_history()
        for event in self.session.events:
            self.left.add_history(event)
        self.left.set_active(2)
        self.right.set_wave(WAVES[2])
        self.background.reset()
        self.center.brain.reset()

    # ================================================================ actions
    def select_wave(self, index: int) -> None:
        old = WAVES[self.engine.target_index]
        if not self.engine.set_target(index):
            return
        new = WAVES[index]
        event = self.session.record_event(old.name, new.name)
        self.left.add_history(event)
        self.left.set_active(index)
        self.right.set_wave(new)
        self.background.grow(0.3)
        if self.narration_on:
            self.narrator.speak(new.narration)

    def toggle_pause(self) -> None:
        self.paused = not self.paused
        log.info("Simulation %s", "paused" if self.paused else "resumed")
        if self.audio and self.audio.enabled:
            self.audio.set_volume(0.0 if self.paused else self.top_bar.volume.value() / 100)

    def reset(self) -> None:
        log.info("Session reset")
        self.narrator.stop()
        self._reset_state()
        self.paused = False
        self.toast.show_message("Session reset · Alpha baseline")

    def toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()
        self.top_bar.set_checked("fullscreen", self.isFullScreen())

    def exit_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
            self.top_bar.set_checked("fullscreen", False)

    def _on_volume(self, volume: float) -> None:
        if self.audio:
            self.audio.set_volume(volume)

    def _on_caption(self, text: str) -> None:
        self.center.brain.caption = text
        if self.vr_window:
            self.vr_window.set_caption(text)

    def _on_action(self, key: str) -> None:
        if key == "3d":
            on, msg = self.center.toggle_3d()
            self.top_bar.set_checked("3d", on)
            self.toast.show_message(msg)
        elif key == "binaural":
            self._toggle_binaural()
        elif key == "narrate":
            self.narration_on = not self.narration_on
            self.top_bar.set_checked("narrate", self.narration_on)
            if self.narration_on:
                self.narrator.speak(WAVES[self.engine.target_index].narration)
                suffix = "" if self.narrator.has_voice else " (captions only – no TTS engine found)"
                self.toast.show_message("Voice narration on" + suffix)
            else:
                self.narrator.stop()
                self._on_caption("")
                self.toast.show_message("Voice narration off")
        elif key == "vr":
            self._toggle_vr()
        elif key == "screen":
            idx = screens.screen_index_of(self) + 1
            screen = screens.move_to_screen(self, idx)
            if screen is not None:
                count = len(screens.available_screens())
                self.toast.show_message(f"Display {idx % count + 1}/{count}: {screens.describe_screen(screen)}")
        elif key == "screenshot":
            try:
                path = screens.save_screenshot(self)
                self.toast.show_message(f"Screenshot saved → {path}")
            except OSError as exc:
                self.toast.show_message(f"Screenshot failed: {exc}")
        elif key == "csv":
            self.export_session()
        elif key == "fullscreen":
            self.toggle_fullscreen()

    def _toggle_binaural(self) -> None:
        if self.audio is None:
            self.top_bar.set_checked("binaural", False)
            self.toast.show_message("Audio disabled (--no-audio)")
            return
        state = self.audio.set_enabled(not self.audio.enabled)
        self.top_bar.set_checked("binaural", state)
        if state:
            self.audio.set_volume(self.top_bar.volume.value() / 100)
            self.toast.show_message("Binaural beats on – use headphones")
        elif self.audio.error:
            self.toast.show_message(f"Audio unavailable: {self.audio.error}")
        else:
            self.toast.show_message("Binaural beats off")

    def _toggle_vr(self) -> None:
        if self.vr_window is not None:
            self.vr_window.close()
            return
        self.vr_window = VRWindow()
        self.vr_window.closed.connect(self._on_vr_closed)
        all_screens = screens.available_screens()
        mine = screens.screen_index_of(self)
        if len(all_screens) > 1:
            target = all_screens[(mine + 1) % len(all_screens)]
            self.vr_window.setGeometry(target.geometry())
            self.vr_window.showFullScreen()
            self.toast.show_message(f"VR stereo view on {screens.describe_screen(target)}")
        else:
            self.vr_window.show()
            self.toast.show_message("VR stereo view opened (Esc closes)")
        self.top_bar.set_checked("vr", True)
        log.info("VR stereo mode opened")

    def _on_vr_closed(self) -> None:
        self.vr_window = None
        self.top_bar.set_checked("vr", False)
        log.info("VR stereo mode closed")

    def export_session(self) -> None:
        path = timestamped(sessions_dir(), "session", ".csv")
        try:
            samples, events = self.session.export_csv(path)
            self.toast.show_message(f"Session saved → {samples.name} (+ {events.name})", 4000)
        except OSError as exc:
            self.toast.show_message(f"CSV export failed: {exc}")

    # ================================================================ frame loop
    def _tick(self) -> None:
        now = time.perf_counter()
        raw_dt = now - self._last
        self._last = now
        if raw_dt > 0:
            self._tick_rate += (1.0 / raw_dt - self._tick_rate) * 0.05
        self._fps_elapsed += raw_dt
        if self._fps_elapsed >= 0.5:
            painted = self.background.frames_painted
            self._fps = (painted - self._fps_painted) / self._fps_elapsed
            self._fps_painted, self._fps_elapsed = painted, 0.0
        dt = 0.0 if self.paused else min(raw_dt, 0.1)

        if dt > 0:
            self.engine.update(dt)
            self.generator.step(dt, self.engine.weights)
            self._acc_analysis += dt
            self._acc_predict += dt
            self._acc_band += dt

        snap = self.engine.snapshot(paused=self.paused)
        self._adapt_quality(raw_dt)

        if self._acc_analysis >= self.ANALYSIS_INTERVAL:
            self._acc_analysis = 0.0
            self._spectrum = self.analyzer.analyze(self.generator.window(4.0))
            self.center.set_spectrum(self._spectrum, snap.dominant_index)

        if self._acc_band >= self.BAND_INTERVAL:
            self._acc_band = 0.0
            band = self.analyzer.bandpass(self.generator.window(6.0), snap.target_index)
            self.center.eeg.set_band_overlay(band)

        if self._acc_predict >= self.PREDICT_INTERVAL and self._spectrum is not None:
            self._acc_predict = 0.0
            pred = self.predictor.predict(self._spectrum.band_power)
            if pred is not None:
                self._prediction = pred
                self.right.set_prediction(pred, snap)
                if not self._model_announced:
                    self._model_announced = True
                    self.right.set_model_info(
                        f"MLP 5→24→8 (NumPy) trained at launch on 720 simulated EEG windows · "
                        f"held-out accuracy {self.predictor.accuracy * 100:.0f}%. Educational demo – "
                        f"not a diagnostic tool.")
            elif self.predictor.error:
                self.right.set_model_info(f"Model error: {self.predictor.error}")

        if dt > 0:
            if self.session.tick(dt, WAVES[snap.target_index].name):
                self._record_sample(snap)
            if self.audio is not None:
                self.audio.set_beat_frequency(self.center.dominant_hz or snap.peak_hz)

        # ---- render
        signal = self.generator.window(6.0)
        self.top_bar.advance(raw_dt, snap, self.session.elapsed, self._fps)
        self.top_bar.status.screen_label = self._screen_label()
        self.left.advance(dt if dt > 0 else 0.0, snap, self.session.elapsed)
        self.center.brain.fps = self._fps
        self.center.advance(dt, snap, signal)
        self.right.advance(dt, snap)
        if self.vr_window is not None:
            self.vr_window.advance(dt, snap, self._fps)
        # The backdrop invalidates the whole window; doing it last lets Qt merge every
        # child invalidation above into this single full-window repaint pass.
        self.background.advance(dt, snap)

    def _adapt_quality(self, raw_dt: float) -> None:
        """Scale particle budgets so slower machines keep a fluid frame rate."""
        self._quality_timer += raw_dt
        if self._quality_timer < 2.0:
            return
        self._quality_timer = 0.0
        ratio = self._tick_rate / self._target_fps
        if ratio < 0.8 and self._quality > 0.35:
            self._quality = max(0.35, self._quality - 0.15)
        elif ratio > 0.95 and self._quality < 1.0:
            self._quality = min(1.0, self._quality + 0.05)
        else:
            return
        self.background.quality = self._quality
        self.center.brain.quality = self._quality
        log.debug("Render quality → %.2f (%.0f FPS painted)", self._quality, self._fps)

    def _record_sample(self, snap) -> None:
        spec = self._spectrum
        rel = spec.relative_power if spec is not None else np.zeros(len(WAVES))
        rms = spec.rms_uv if spec is not None else 0.0
        pred = self._prediction
        self.session.record_sample(
            target_wave=WAVES[snap.target_index].name,
            dominant_wave=WAVES[snap.dominant_index].name,
            dominant_hz=self.center.dominant_hz,
            weights=snap.weights,
            relative_power=rel,
            activity=snap.activity,
            signal_rms=rms,
            cognitive_state=pred.top_label if pred else "",
            cognitive_confidence=pred.confidence if pred else 0.0,
            emotions=snap.emotions,
        )
        if len(self.session.samples) % 8 == 0:
            self.left.set_time_in_state(self.session.time_in_state)

    def _screen_label(self) -> str:
        all_screens = screens.available_screens()
        idx = screens.screen_index_of(self)
        return f"DISPLAY {idx + 1}/{max(1, len(all_screens))}"

    # ================================================================ lifecycle
    def closeEvent(self, event: QCloseEvent) -> None:
        self.timer.stop()
        self.predictor.stop_training()
        if self.vr_window is not None:
            self.vr_window.close()
        if self.audio is not None:
            self.audio.close()
        self.narrator.shutdown()
        log.info("NeuroWave Explorer closed after %s",
                 SessionRecorder.format_elapsed(self.session.elapsed))
        super().closeEvent(event)
