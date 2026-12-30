# NeuroWave Explorer — Brainwave Visualization Simulator

**A real-time brainwave visualization simulator: synthetic EEG, live signal processing and a neural-network classifier behind a JARVIS-style desktop interface.**

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyQt6](https://img.shields.io/badge/GUI-PyQt6-41CD52?logo=qt&logoColor=white)](https://www.riverbankcomputing.com/software/pyqt/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

![NeuroWave Explorer — Theta mode](docs/screenshots/theta.png)

Pick one of the five classic EEG states (δ θ α β γ) with the keyboard and the app synthesizes a matching signal, analyses it live and visualizes it through a holographic brain, an EEG trace, a spectrum analyzer, an oscilloscope and an AI inference panel.

## Highlights

- **Real-time DSP with SciPy:** a 256 Hz synthetic EEG stream feeds Welch power spectra, absolute and relative band power, a 1/f-compensated dominant frequency and zero-phase band-pass filters, all running live alongside the animation on a single frame clock.
- **NumPy neural network trained at startup:** a 5→24→8 network written from scratch in NumPy trains in a separate process on about 720 simulated EEG windows (around 95% held-out accuracy), then classifies the live signal twice a second.
- **OpenGL 3D:** a procedurally generated, GPU-rendered 3D brain with cortical folding, per-vertex colours recomputed every frame in NumPy and travelling activation hot-spots, alongside the 2D holographic view.
- **Custom QPainter rendering:** the brain hologram, animated neural-network backdrop, oscilloscope, spectrum and meters are all hand-drawn widgets, using cached pixmap layers, NumPy-vectorized particles and batched drawing.
- **Profiling and optimization:** I measured every paint pass and the frame loop, then cut mean frame time from 70.6 ms to 25.5 ms, taking the app from about 14 → 25–40 FPS depending on hardware. Follow-up work moved model training off the UI process and added adaptive quality and an opt-in Performance mode with frame pacing.

## My role / how it was built

I built NeuroWave Explorer through AI pair-programming with Claude (Anthropic's Claude Code). I directed the project: I set the features, design and constraints, reviewed the changes, tested the app on real hardware, profiled it and iterated on performance and layout. [`CLAUDE.md`](CLAUDE.md) is the working brief the AI followed: the architecture, conventions and rules for the codebase.

> **Important:** NeuroWave Explorer does **not** read, record or measure real brain signals. You pick a brainwave state with the keyboard, and the app *synthesizes* a signal with realistic EEG properties so you can learn and explore. Nothing it shows (cognitive predictions, emotions, activity %) is a measurement or a diagnosis.

---

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m app.main            # or: python app/main.py
```

You need Python 3.12 or newer. The app was tested on Python 3.14 with PyQt6 6.12, PyQtGraph 0.14, NumPy 2.5 and SciPy 1.18.

| Option | Effect |
|---|---|
| `--fps 60` | Target frame rate (15–240) |
| `--screen 2` | Open on monitor 2 |
| `--fullscreen` | Start in fullscreen |
| `--no-audio` | Turn off the binaural audio engine |
| `--opengl` | Render the PyQtGraph plots through OpenGL (GPU) |
| `--debug` | Verbose logging |

**Optional system packages**

- **Linux audio:** `sudo apt install libportaudio2`. This is what `sounddevice` uses for binaural beats.
- **Linux voice:** `sudo apt install espeak-ng`. macOS uses its built-in `say` command and Windows uses its built-in SAPI voice through PowerShell, so neither needs anything extra.
- **Linux Qt:** `sudo apt install libxcb-cursor0` (Qt 6.5+ needs it for the xcb platform).

If audio, voice or OpenGL is missing, that one feature turns itself off and the rest of the app keeps working. Without a voice engine, narration still appears as on-screen captions.

### Launching on Windows

Double-click `Launch-NeuroWave.bat` in the project folder. The first run finds Python (the `py -3` launcher, else `python`), creates `.venv` and installs `requirements.txt`, which takes a minute. After that it starts the app straight away with no console window, reinstalling only when `requirements.txt` changes.

```bat
Launch-NeuroWave.bat --fullscreen --screen 2   :: options from the table above pass through
Launch-NeuroWave.bat debug                     :: run in the console with --debug; pauses on error
```

---

## Controls

| Key | Action | Key | Action |
|---|---|---|---|
| `1` | Delta (0.5–4 Hz) | `D` | Switch between the 2D hologram and the 3D OpenGL brain |
| `2` | Theta (4–8 Hz) | `B` | Binaural beats on/off (use headphones) |
| `3` | Alpha (8–12 Hz) | `N` | Voice narration on/off |
| `4` | Beta (12–30 Hz) | `V` | VR side-by-side stereo window |
| `5` | Gamma (30–100 Hz) | `M` | Move the window to the next monitor |
| `Space` | Pause / resume | `S` | Save a PNG screenshot |
| `R` | Reset session | `C` | Save session data to CSV |
| `F` | Fullscreen | `Esc` | Leave fullscreen / close the VR window |
| `P` | Performance mode on/off (remembered) | | |

The buttons in the top command bar do the same things. Click the oscilloscope to switch between the Y–T sweep and the X–Y phase plot.

Files are saved under `~/NeuroWaveExplorer/` in `screenshots/`, `sessions/` and `logs/`.

---

## What's on screen

**Left panel.** The animated brand title, five wave-selection buttons with live mini-waveforms, the current-state indicator (pulsing orb, frequency, transition-sync bar, session timer) and a session console with tabs for **Keys**, **History** (time spent in each state plus a list of every transition) and **Log** (the live wave-state log).

**Center panel**

- **Holographic brain.** A 3D-style, semi-transparent brain inside rotating HUD rings. It changes color with the wave, pulses, sends out particle streams from the cortex, lights up neural activations and shows electric arcs in fast states. Press `D` to switch to the **OpenGL 3D model**: a procedural two-hemisphere mesh with folded cortex, per-vertex activation hot-spots, inner neurons and synapses, and an orbiting camera.
- **Meters.** A brain-activity gauge, a signal-strength indicator (RMS, clarity, SNR with a sparkline) and an energy field made of interference patterns.
- **EEG signal.** The last 5 seconds of the synthetic trace, drawn with a glow. A dashed overlay shows the selected band isolated with a Butterworth band-pass filter, next to a large live readout of the dominant frequency.
- **Spectrum analyzer.** A Welch PSD on a logarithmic 0.5–100 Hz axis, with bars colored by band, peak-hold caps and a marker at the dominant frequency.
- **Oscilloscope.** A trigger-stabilized phosphor display whose timebase adapts to the signal, or an X–Y phase plot.

**Right panel.** A scientific explanation of the selected wave (frequency range, primary function, associated mental state, real-world examples, neuroscience background, visual interpretation), an emotional-state panel, and the AI cognitive-state panel.

**Background.** An animated neural network: drifting neurons, synapses that fade with distance, action potentials traveling along synapses, ambient particles, and new neurons growing in whenever the state changes.

---

## Screenshots

| 3D OpenGL brain (Beta) | VR side-by-side stereo |
|---|---|
| ![3D brain](docs/screenshots/beta_3d.png) | ![VR stereo](docs/screenshots/vr_stereo.png) |

---

## How the simulation works

1. **`BrainStateEngine`** (`models/brain_state.py`) keeps a mix of the five bands. When you pick a state, the mix glides toward the new target with an exponential time constant of about 1.1 s. Neighboring bands keep a small share, as they do in real EEG. Every visual setting (colors, tempo, pulse rate, particle size and density, glow, activity) is a weighted blend of the per-band values. That blending produces the smooth transitions and color morphing.
2. **`EEGSignalGenerator`** (`models/signal_generator.py`) builds each band from a small set of oscillators. Their frequencies wander randomly inside the band, slow envelopes make them wax and wane, and they sit on top of 1/f (pink) noise. Phase stays continuous from frame to frame at 256 Hz.
3. **`SpectralAnalyzer`** (`models/analysis.py`, SciPy) computes the Welch PSD, absolute and relative band power, a 1/f-compensated dominant frequency, RMS, and zero-phase band-pass filters.
4. **`CognitivePredictor`** (`models/cognitive_predictor.py`) trains a **5→24→8 neural network written in NumPy** in a background thread at launch. Its training data are about 720 EEG windows synthesized by the same generator from jittered prototypes of eight cognitive states. Held-out accuracy is around 95%. While the app runs, the network classifies log band-powers from the live signal; the output is temperature-calibrated, smoothed over time and turned into a short sentence of insight. It shows how EEG state classifiers work in principle; it is not a real assessment.
5. **`SessionRecorder`** (`models/session.py`) logs every transition, records a 4 Hz stream of measurements and writes two files: `session_*.csv` (weights, relative power, dominant Hz, activity, RMS, cognitive state, emotions) and `session_*_events.csv` (transitions and time-in-state summary).

**Pulse rates.** Brainwaves from 4 to 100 Hz are too fast to see as a pulse. The brain glow and the network therefore pulse at a *perceptual* rate that rises with the band (about 0.55 Hz for delta up to about 3.6 Hz for gamma). The waveform, spectrum, oscilloscope and binaural beat all use the real simulated frequencies.

**Binaural beats.** The left ear gets a 200 Hz carrier and the right ear gets 200 Hz plus the dominant frequency. The beat is capped at 45 Hz, because faster beats are not heard binaurally. The beat glides smoothly between states, and gain ramps prevent clicks.

**VR mode.** Opens a side-by-side stereo window, fullscreen on a second monitor if you have one. The two eyes use opposite parallax offsets on the brain's depth layers, so it works with Cardboard-style phone viewers, SBS 3D displays, or VR desktop-mirroring apps.

---

## Performance

- One precise frame clock drives everything, targeting 60 FPS (v-sync and 4× MSAA are requested).
- Expensive analysis runs less often: the spectrum at 20 Hz, the band filter at 10 Hz and the neural-network inference at 2 Hz.
- Costly layers are rendered once and cached as pixmaps: the colour field and grid of the backdrop, the frosted glass cards, and the brain's cortical folds. The full-window repaint is requested last in each frame so Qt draws everything in a single pass.
- Particle simulation is vectorized with NumPy, and drawing is grouped by alpha level.
- **Adaptive quality:** if the frame rate stays below 80% of the target, particle budgets shrink automatically (down to 35%) and grow back when there is spare time.
- Model training runs in a separate process (it would otherwise hold Python's GIL and stall the UI); narration and audio synthesis run on background threads.
- The **RENDER FPS** readout counts frames actually painted, measured over half-second windows. Its label shows the frame-clock rate (`RENDER @60`).
- **Performance mode** (`P` or the **PERF** button; off by default, and the choice is remembered) is for slower machines:
  - It draws thinner and fewer synapse lines in the backdrop, half the ambient particles, and a single-pass EEG glow.
  - It paces the frame clock: if fewer than 55 frames per second are painted for 3 seconds, the clock locks to a steady 30 FPS (`RENDER @30 LOCK`). It returns to 60 once a frame takes less than 75% of the 60 FPS budget.
- The 3D brain and, with `--opengl`, the plots render on the GPU through OpenGL.

---

## Project structure

```
NeuroWaveExplorer/
├── requirements.txt
├── README.md  LICENSE
├── CLAUDE.md                       # architecture and rules for AI-assisted development
├── Launch-NeuroWave.bat            # Windows double-click launcher
├── docs/screenshots/
└── app/
    ├── main.py                     # entry point, CLI, Qt/OpenGL setup
    ├── assets/icon.svg
    ├── models/
    │   ├── brainwave.py            # wave definitions, theme and science content
    │   ├── brain_state.py          # smooth mixture transitions, snapshots
    │   ├── signal_generator.py     # synthetic EEG
    │   ├── analysis.py             # Welch PSD, band power, filters
    │   ├── cognitive_predictor.py  # NumPy MLP trained on simulated EEG
    │   └── session.py              # history, logging, CSV export
    ├── ui/
    │   ├── theme.py                # palette, fonts, stylesheet
    │   ├── widgets.py              # glass cards, gradient title, buttons, bars, toast
    │   ├── top_bar.py              # JARVIS command/status bar
    │   ├── left_panel.py  center_panel.py  right_panel.py
    │   ├── vr_window.py            # stereo SBS view
    │   └── main_window.py          # controller and frame loop
    ├── visualization/
    │   ├── neural_background.py    # animated network backdrop
    │   ├── brain_widget.py         # holographic brain and HUD
    │   ├── brain3d.py              # OpenGL 3D brain
    │   ├── eeg_plot.py  spectrum.py  oscilloscope.py  meters.py
    └── utilities/
        ├── audio_engine.py         # binaural beats (sounddevice)
        ├── narrator.py             # threaded TTS with captions
        ├── screens.py              # multi-monitor and screenshots
        ├── logger.py  paths.py
```

---

## Disclaimer

This software is for education and demonstration only. It is not a medical device and makes no claims about your brain activity, mental health or cognition. If you have a condition affected by rhythmic sound, such as epilepsy, talk to a clinician before using binaural audio.

## License

[MIT](LICENSE) © 2026 Gael
