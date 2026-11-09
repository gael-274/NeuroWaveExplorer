"""
Brainwave state definitions.

Every simulated brainwave mode is described by an immutable :class:`WaveState`
record that bundles the scientific facts (frequency band, function,
neuroscience background), the presentation theme (colours, animation tempo,
particle behaviour) and the affective profile used by the emotion panel.

The rest of the application treats this module as the single source of truth:
the signal generator reads the frequency bands, the visualisations read the
theme, and the information panels read the descriptive text.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

RGB = Tuple[int, int, int]

#: Emotion axes shown in the "Emotional State" panel (order matters for display).
EMOTION_AXES: Tuple[str, ...] = (
    "Calm",
    "Joy",
    "Curiosity",
    "Focus",
    "Anxiety",
    "Drowsiness",
    "Euphoria",
)


def hex_to_rgb(value: str) -> RGB:
    """Convert ``#RRGGBB`` into an ``(r, g, b)`` tuple."""
    value = value.lstrip("#")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


@dataclass(frozen=True)
class WaveState:
    """Complete description of one brainwave band / simulated mental mode."""

    index: int
    key: str
    name: str
    symbol: str
    low_hz: float
    high_hz: float
    peak_hz: float
    primary_hex: str
    secondary_hex: str

    # ----- animation behaviour -------------------------------------------------
    speed: float               # global animation tempo multiplier
    visual_pulse_hz: float     # perceptible pulse rate used for glow / brain pulsing
    particle_size: float       # base particle radius (px)
    particle_density: float    # particle count multiplier
    glow: float                # glow intensity 0..1
    arousal: float             # 0 (deep sleep) .. 1 (peak arousal) – drives activity meter
    amplitude_uv: float        # typical scalp amplitude used by the signal generator

    # ----- descriptive content -------------------------------------------------
    meanings: Tuple[str, ...]
    visual_effects: Tuple[str, ...]
    primary_function: str
    mental_state: str
    examples: Tuple[str, ...]
    neuroscience: str
    visual_interpretation: str
    narration: str
    emotions: Dict[str, float] = field(default_factory=dict)

    @property
    def primary_rgb(self) -> RGB:
        return hex_to_rgb(self.primary_hex)

    @property
    def secondary_rgb(self) -> RGB:
        return hex_to_rgb(self.secondary_hex)

    @property
    def range_label(self) -> str:
        low = f"{self.low_hz:g}"
        high = f"{self.high_hz:g}"
        return f"{low}–{high} Hz"


WAVES: Tuple[WaveState, ...] = (
    WaveState(
        index=0,
        key="1",
        name="Delta",
        symbol="δ",
        low_hz=0.5,
        high_hz=4.0,
        peak_hz=2.0,
        primary_hex="#3B2FBF",      # deep indigo
        secondary_hex="#1E90FF",    # electric blue
        speed=0.35,
        visual_pulse_hz=0.55,
        particle_size=5.5,
        particle_density=0.55,
        glow=0.95,
        arousal=0.08,
        amplitude_uv=55.0,
        meanings=("Deep sleep", "Healing", "Physical restoration", "Unconscious processing"),
        visual_effects=("Slow waves", "Deep pulse glow", "Large neural particles"),
        primary_function="Restorative deep sleep and unconscious bodily regulation.",
        mental_state="Dreamless, non-REM stage N3 (slow-wave) sleep; no conscious awareness.",
        examples=(
            "The deepest, dreamless sleep in the first third of the night",
            "Recovery sleep after a period of sleep deprivation",
            "The dominant rhythm of sleeping infants",
            "Anaesthesia and other deeply unconscious states",
        ),
        neuroscience=(
            "Delta activity is the hallmark of slow-wave (N3) sleep. Large populations of cortical "
            "neurons alternate in near-synchrony between depolarised 'up' states and silent 'down' "
            "states, orchestrated by thalamocortical loops. The result is the highest-amplitude "
            "rhythm in scalp EEG, often 75–200 µV. Slow-wave sleep coincides with peak growth-hormone "
            "release, enhanced glymphatic clearance of metabolic waste and the coupling of slow "
            "oscillations with sleep spindles and hippocampal ripples – a dialogue believed to move "
            "fresh memories from the hippocampus into long-term cortical storage. In awake adults, "
            "prominent focal delta is usually a clinical sign of dysfunction."
        ),
        visual_interpretation=(
            "Long, rolling waveforms and a slow, deep pulse of the central brain represent massive "
            "neuronal synchrony. Particles are large and drift lazily, the network barely fires, and "
            "the indigo-blue palette evokes the darkness of deep sleep."
        ),
        narration=(
            "Delta waves. Point five to four hertz. These are the slowest and largest brain rhythms, "
            "dominating deep, dreamless sleep. Vast networks of neurons fire together in slow, rolling "
            "waves, while the body restores tissue, clears metabolic waste, and consolidates memory."
        ),
        emotions={"Calm": 0.85, "Joy": 0.20, "Curiosity": 0.05, "Focus": 0.05,
                  "Anxiety": 0.03, "Drowsiness": 0.95, "Euphoria": 0.10},
    ),
    WaveState(
        index=1,
        key="2",
        name="Theta",
        symbol="θ",
        low_hz=4.0,
        high_hz=8.0,
        peak_hz=6.0,
        primary_hex="#8A2BE2",      # purple
        secondary_hex="#FF2BD6",    # magenta
        speed=0.6,
        visual_pulse_hz=0.9,
        particle_size=4.2,
        particle_density=0.8,
        glow=0.8,
        arousal=0.28,
        amplitude_uv=38.0,
        meanings=("Meditation", "Creativity", "Dreaming", "Intuition"),
        visual_effects=("Flowing particle streams", "Soft pulsing network"),
        primary_function="Memory encoding, internal attention and the gateway between wake and sleep.",
        mental_state="Deep meditation, hypnagogic drowsiness, REM dreaming and absorbed daydreaming.",
        examples=(
            "The drifting, image-rich moments just before falling asleep",
            "'Highway hypnosis' – driving a familiar route on autopilot",
            "Deep, inward-focused meditation",
            "A sudden creative idea while showering or daydreaming",
        ),
        neuroscience=(
            "Theta is most famous as the hippocampal rhythm that organises spatial navigation and "
            "memory encoding: place cells fire at progressively earlier theta phases as an animal moves "
            "through a location ('phase precession'). In humans, frontal-midline theta generated near "
            "the anterior cingulate cortex rises during working-memory load, error monitoring and "
            "focused meditation. Theta also dominates REM sleep and the hypnagogic transition into "
            "sleep. Nested theta–gamma coupling, in which fast gamma bursts ride on each theta cycle, "
            "is thought to be one of the brain's methods for sequencing items in memory."
        ),
        visual_interpretation=(
            "Purple-magenta particle streams flow like a river of imagery, while the network breathes "
            "with a soft, rhythmic pulse – a picture of the inward, dream-like and associative quality "
            "of theta-dominant states."
        ),
        narration=(
            "Theta waves. Four to eight hertz. Theta rhythms appear in deep meditation, dreaming, and the "
            "twilight state between waking and sleep. Generated strongly by the hippocampus, they help "
            "encode memories and are linked with creativity, imagery, and intuition."
        ),
        emotions={"Calm": 0.70, "Joy": 0.45, "Curiosity": 0.65, "Focus": 0.25,
                  "Anxiety": 0.08, "Drowsiness": 0.55, "Euphoria": 0.35},
    ),
    WaveState(
        index=2,
        key="3",
        name="Alpha",
        symbol="α",
        low_hz=8.0,
        high_hz=12.0,
        peak_hz=10.0,
        primary_hex="#1DE9B6",      # turquoise
        secondary_hex="#00E5FF",    # cyan
        speed=0.85,
        visual_pulse_hz=1.25,
        particle_size=3.6,
        particle_density=1.0,
        glow=0.65,
        arousal=0.45,
        amplitude_uv=42.0,
        meanings=("Relaxation", "Calm focus", "Reduced stress"),
        visual_effects=("Smooth waveform", "Calm floating neurons"),
        primary_function="Relaxed wakefulness and active inhibition of task-irrelevant sensory input.",
        mental_state="Calm, alert and relaxed – classically with the eyes closed.",
        examples=(
            "Closing your eyes and taking a few slow breaths",
            "The calm after a yoga or stretching session",
            "Reading something enjoyable without effort",
            "A gentle walk in nature",
        ),
        neuroscience=(
            "Alpha was the first human EEG rhythm ever recorded, by Hans Berger in 1929. The posterior "
            "dominant rhythm (typically around 10 Hz) is strongest over occipital cortex when the eyes are "
            "closed and is suppressed when they open – the 'Berger effect'. Rather than reflecting an idle "
            "brain, alpha is now understood as 'gating by inhibition': thalamocortical circuits raise alpha "
            "power in regions whose input is currently irrelevant, steering processing resources elsewhere. "
            "Each person has a characteristic individual alpha frequency that slows with age and has been "
            "linked to processing speed."
        ),
        visual_interpretation=(
            "A clean, sinusoidal waveform and gently floating neurons express regular, well-organised "
            "rhythmicity. The turquoise-cyan palette and unhurried pulse convey calm, balanced readiness."
        ),
        narration=(
            "Alpha waves. Eight to twelve hertz. Alpha is the rhythm of relaxed wakefulness, strongest "
            "when you close your eyes and let your mind settle. It reflects calm focus and the brain "
            "actively quieting distractions, and it is associated with reduced stress."
        ),
        emotions={"Calm": 0.90, "Joy": 0.60, "Curiosity": 0.45, "Focus": 0.50,
                  "Anxiety": 0.10, "Drowsiness": 0.20, "Euphoria": 0.30},
    ),
    WaveState(
        index=3,
        key="4",
        name="Beta",
        symbol="β",
        low_hz=12.0,
        high_hz=30.0,
        peak_hz=20.0,
        primary_hex="#FF8C00",      # orange
        secondary_hex="#FFD700",    # gold
        speed=1.35,
        visual_pulse_hz=2.2,
        particle_size=3.0,
        particle_density=1.3,
        glow=0.75,
        arousal=0.72,
        amplitude_uv=16.0,
        meanings=("Active thinking", "Concentration", "Problem solving", "Alertness"),
        visual_effects=("Faster neural activity", "Brighter pulse effects"),
        primary_function="Active, externally focused cognition and maintenance of the current motor/cognitive set.",
        mental_state="Alert, engaged, concentrating – and, at high levels, tense or anxious.",
        examples=(
            "Working through a difficult maths problem",
            "Taking part in a fast-paced discussion or debate",
            "Driving in heavy, unpredictable traffic",
            "Studying intensively before an exam",
        ),
        neuroscience=(
            "Beta activity is prominent over frontal and sensorimotor cortex during alert, engaged "
            "wakefulness. Over motor cortex it drops sharply before and during movement (event-related "
            "desynchronisation) and overshoots afterwards ('post-movement beta rebound'), which has led to "
            "the idea that beta signals maintenance of the current motor or cognitive state. Beta rhythms "
            "depend strongly on GABAergic inhibitory interneurons – benzodiazepines measurably increase beta "
            "power. Excessive beta synchrony in the basal ganglia is a well-studied biomarker in Parkinson's "
            "disease, and elevated high-beta is often observed during anxiety and rumination."
        ),
        visual_interpretation=(
            "Faster, denser waveforms and quickly firing network pulses depict a busy, engaged cortex. The "
            "orange-gold palette and brighter pulses communicate energy, alertness and task focus."
        ),
        narration=(
            "Beta waves. Twelve to thirty hertz. Beta dominates the alert, thinking brain: concentrating, "
            "solving problems, and engaging with the world. Moderate beta supports focus, while very high "
            "beta is often linked with stress and anxiety."
        ),
        emotions={"Calm": 0.30, "Joy": 0.40, "Curiosity": 0.55, "Focus": 0.90,
                  "Anxiety": 0.45, "Drowsiness": 0.05, "Euphoria": 0.20},
    ),
    WaveState(
        index=4,
        key="5",
        name="Gamma",
        symbol="γ",
        low_hz=30.0,
        high_hz=100.0,
        peak_hz=40.0,
        primary_hex="#FF1744",      # red
        secondary_hex="#FF2E9A",    # neon pink
        speed=2.1,
        visual_pulse_hz=3.6,
        particle_size=2.4,
        particle_density=1.8,
        glow=1.0,
        arousal=0.92,
        amplitude_uv=8.0,
        meanings=("Peak cognition", "Learning", "Memory processing", "Awareness"),
        visual_effects=("High-speed neural bursts", "Intense particle system", "Dynamic electric effects"),
        primary_function="Binding of information across brain regions, attention and memory processing.",
        mental_state="Highly focused, integrative awareness – insight, vivid recall and peak processing.",
        examples=(
            "The 'aha!' moment when a solution suddenly clicks",
            "Intense focus integrating sight, sound and touch",
            "Experienced meditators practising compassion meditation",
            "Recalling a vivid, detailed memory",
        ),
        neuroscience=(
            "Gamma oscillations, centred near 40 Hz, arise largely from fast-spiking parvalbumin-positive "
            "interneurons rhythmically inhibiting excitatory pyramidal cells (the 'PING' mechanism). Gamma "
            "synchrony increases with attention, working memory and sensory binding, and has been proposed "
            "as a mechanism for linking features processed in different areas into a single percept. "
            "Long-term meditators can generate unusually high-amplitude gamma (Lutz et al., 2004), and 40 Hz "
            "sensory stimulation is being investigated in Alzheimer's research. Scalp gamma is small and "
            "easily contaminated by muscle activity, so real measurements require careful artefact control."
        ),
        visual_interpretation=(
            "High-speed neural bursts, electric arcs and an intense particle storm portray rapid, widespread "
            "synchronisation. The red-to-neon-pink palette and flickering energy express peak activation."
        ),
        narration=(
            "Gamma waves. Thirty to one hundred hertz. The fastest brain rhythms, gamma waves are linked "
            "to peak concentration, learning, memory processing, and conscious awareness. They may help "
            "bind information from different brain regions into a single, unified experience."
        ),
        emotions={"Calm": 0.35, "Joy": 0.70, "Curiosity": 0.85, "Focus": 0.85,
                  "Anxiety": 0.20, "Drowsiness": 0.02, "Euphoria": 0.80},
    ),
)

WAVE_BY_KEY: Dict[str, WaveState] = {w.key: w for w in WAVES}
WAVE_BY_NAME: Dict[str, WaveState] = {w.name: w for w in WAVES}
DEFAULT_WAVE_INDEX = 2  # Alpha – a calm, neutral starting point
