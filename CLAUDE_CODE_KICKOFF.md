# Building NeuroWave Explorer with Claude Code

## Setup (one time)
1. Install Python 3.12+ and Node.js 18+.
2. Install Claude Code: `npm install -g @anthropic-ai/claude-code`
3. Unzip this project, then in a terminal:
   ```bash
   cd NeuroWaveExplorer
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   claude
   ```
   Claude Code reads `CLAUDE.md` automatically, so it already knows the architecture and the rules.

---

## Path A — Continue from this codebase (recommended)
Paste this as your first message:

> Read CLAUDE.md and README.md, then run the app and lint it. Profile it on this machine: add a temporary timing harness around each widget's paintEvent and around MainWindow._tick, run for 10 seconds, and report average milliseconds per frame. If any widget pushes us below 60 FPS, optimize it while following the performance rules in CLAUDE.md. Remove the harness when you're done. Then give me a short report.

Good follow-ups, one at a time:
- "Package the app as a standalone executable with PyInstaller (one folder, include app/assets, hide the console window). Test the build."
- "Add a settings dialog (transition speed, particle quality, binaural carrier frequency, narration on/off) that is saved with QSettings."
- "Add pytest tests for models/ covering signal generator frequency content, transition behaviour, CSV export round trip and predictor accuracy above 85%."
- "Replace the procedural 3D brain with a more anatomical mesh generated in code, keeping the vertex-colour activation system."
- "Add a guided 'tour' mode that steps through δ→γ automatically with narration."

---

## Path B — Rebuild from scratch, phase by phase
Start an empty folder that contains only `CLAUDE.md` and `README.md` (they serve as the spec). Send one phase at a time and run the app after each one.

1. **Models:** "Using README.md and CLAUDE.md as the spec, implement app/models/ completely: brainwave.py, brain_state.py, signal_generator.py, analysis.py, cognitive_predictor.py and session.py. Add a quick script that checks each simulated mode's dominant frequency and the predictor's accuracy."
2. **Shell:** "Implement ui/theme.py, ui/widgets.py (GlassCard with a pixmap cache, GradientTitle, WaveButton, AnimatedBar, Toast) and a MainWindow with the 60 Hz frame clock, the three-panel layout and all keyboard shortcuts."
3. **Core visuals:** "Implement visualization/neural_background.py, eeg_plot.py, spectrum.py (log axis), oscilloscope.py (Y–T triggered and X–Y) and meters.py, then wire them into the center panel."
4. **Brain:** "Implement visualization/brain_widget.py: a holographic sagittal-view brain with flow-field cortical folds cached as a pixmap, activations, particle streams, gamma arcs and a JARVIS HUD, with eye_offset parallax for stereo."
5. **3D and VR:** "Implement visualization/brain3d.py (pyqtgraph.opengl, procedural hemispheres, edgeHilight shader, activation hot-spots, orbiting camera) and ui/vr_window.py (side-by-side stereo, opens on a second monitor)."
6. **Info panels:** "Implement the right panel (science HTML, emotions, AI cognitive bars and insight text) and the left panel (state indicator, history, live log)."
7. **Extras:** "Implement utilities: binaural audio engine, threaded narrator with captions, multi-monitor helpers, screenshot export, CSV export, rotating logs. Every optional dependency must fail gracefully."
8. **Polish:** "Profile, optimize to 60 FPS, lint, and update the README."
