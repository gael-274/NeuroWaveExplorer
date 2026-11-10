# CLAUDE.md — NeuroWave Explorer

Claude Code reads this file automatically when it starts in this folder. It explains how the project works and the rules to follow when changing it.

## What this is
A PyQt6 desktop app that **simulates** EEG brainwave states (δ θ α β γ), chosen with keys 1–5, and visualizes them in a futuristic JARVIS-style interface.
**Rule 1:** never claim, imply, or add code that reads real brain signals. Every metric shown in the UI is simulated.

## Run / verify
```bash
pip install -r requirements.txt
python -m app.main                         # normal run
python -m app.main --debug --no-audio      # verbose, silent
QT_QPA_PLATFORM=offscreen python -m app.main   # headless smoke test (Ctrl+C to stop; no OpenGL)
python -m pyflakes app                     # lint: only the deliberate pyttsx3 import warning is expected
```
On Linux, `xvfb-run -a python -m app.main` gives a virtual display with OpenGL (Mesa), so the 3D view can be tested without a monitor.

## Architecture (data flow)
`MainWindow._tick` (one ~60 Hz QTimer) → `BrainStateEngine.update` (smoothly blends the five band weights toward the selected state) → `EEGSignalGenerator.step` (256 Hz synthetic signal) → `SpectralAnalyzer` (20 Hz) → `CognitivePredictor` (2 Hz) → `SessionRecorder` (4 Hz samples) → each widget's `advance(dt, snapshot)` → `update()`.

| Folder | Responsibility |
|---|---|
| `app/models/` | Pure logic, no Qt imports. Wave definitions and science text (`brainwave.py`), transitions, signal synthesis, SciPy analysis, the NumPy neural network, session logging and CSV |
| `app/visualization/` | Widgets that draw themselves: background, holographic brain and HUD, OpenGL brain, EEG plot, spectrum, oscilloscope, meters |
| `app/ui/` | Theme, reusable widgets (glass card and others), the three panels, top bar, VR window, main window/controller |
| `app/utilities/` | Audio (binaural beats), narration (text-to-speech), screens and screenshots, logging, paths |

## Conventions
- Every animated widget implements `advance(dt: float, snap: BrainSnapshot)`, updates its own state there, and calls `self.update()`. Never read the clock inside `paintEvent`.
- `dt == 0` means paused: draw the current state but don't advance it.
- Colours come from the snapshot (`snap.primary` / `snap.secondary`, float RGB tuples). Turn them into Qt colours with `theme.qcolor(rgb, alpha)`.
- Wave content (frequencies, colours, text, emotions) lives **only** in `models/brainwave.py`.
- Performance rules: cache static layers as QPixmaps (see `GlassCard`, `NeuralBackground._static_layer`, `BrainWidget._detail_pixmap`); vectorize with NumPy; group drawing by colour; `self.background.advance(...)` must stay **last** in `_tick` so the window repaints in one pass.
- Performance mode (`P`, `MainWindow.set_performance_mode`, stored in QSettings under `render/performance_mode`) is opt-in and off by default. Keep the default look unchanged; lighter drawing goes behind a `performance_mode` flag (backdrop synapses and dust, the single-pass EEG glow). Frame pacing only runs in this mode: painted FPS under 55 for 3 s locks the clock to 30, and it returns to 60 once tick + paint fit in 75 % of a 60 FPS frame. `_adapt_quality` compares against the active clock rate, not the target.
- Layout must fit a 1536×816 (125 %) screen without overlap. Give tall widgets a preferred height plus a smaller minimum with `widgets.FlexHeight.set_flex_height(preferred, minimum)` (never a bare `setMinimumHeight` at the design size), and use `widgets.WrapLabel` for word-wrapped text in panels (a plain wrapped QLabel makes its card rigid). The top bar shortens its buttons by itself (`TopBar.TIERS`); the body scrolls only on screens smaller than the minimums.
- Optional dependencies (sounddevice, pyttsx3, PyOpenGL) must fail gracefully. The app must start without them.
- Type hints, docstrings on modules and classes, no placeholder code.

## Keyboard map (keep in sync with `ui/left_panel.py` SHORTCUTS and the README)
1–5 waves · Space pause · R reset · F fullscreen · Esc exit fullscreen/VR · D 3D · B binaural · N narrate · V VR · M next monitor · S screenshot · C CSV · P performance mode
