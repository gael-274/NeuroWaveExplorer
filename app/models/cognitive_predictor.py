"""
Cognitive state inference – a small neural network trained on simulated EEG.

At start-up (in a background thread) the predictor:

1. Defines prototype *band-mixture* vectors for eight cognitive states.
2. Synthesises hundreds of 4-second EEG windows from jittered versions of those
   mixtures using the very same :class:`EEGSignalGenerator` that drives the UI.
3. Extracts log band-power features with :class:`SpectralAnalyzer`.
4. Trains a 5-24-8 multilayer perceptron (tanh + softmax, Adam optimiser)
   implemented directly in NumPy.

At run time the live signal is analysed and fed through the network; the
output probabilities are temporally smoothed and turned into short natural
language insights.  Because the training data are synthetic, the predictions
describe the *simulation* – they are an educational demonstration of how
EEG-based state classifiers work, not a medical or psychological assessment.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from app.models.analysis import SpectralAnalyzer
from app.models.signal_generator import EEGSignalGenerator

log = logging.getLogger(__name__)

#: (label, prototype mixture over δ θ α β γ, short description)
COGNITIVE_STATES: Tuple[Tuple[str, Tuple[float, ...], str], ...] = (
    ("Deep Sleep", (0.86, 0.08, 0.03, 0.02, 0.01),
     "restorative slow-wave sleep with minimal conscious processing"),
    ("Drowsy / Hypnagogic", (0.42, 0.46, 0.08, 0.03, 0.01),
     "the twilight zone between waking and sleep, rich in imagery"),
    ("Deep Meditation", (0.06, 0.80, 0.10, 0.03, 0.01),
     "inward-focused, absorbed attention with low external engagement"),
    ("Creative Flow", (0.03, 0.44, 0.44, 0.07, 0.02),
     "loose associative thinking balanced with relaxed alertness"),
    ("Relaxed Awareness", (0.02, 0.07, 0.82, 0.07, 0.02),
     "calm, alert wakefulness with low stress"),
    ("Focused Attention", (0.01, 0.02, 0.08, 0.83, 0.06),
     "sustained, goal-directed concentration on a task"),
    ("High Alert / Stress", (0.01, 0.02, 0.03, 0.56, 0.38),
     "heightened arousal, vigilance and possible tension"),
    ("Peak Cognition", (0.01, 0.02, 0.04, 0.10, 0.83),
     "integrative, high-bandwidth processing such as insight or vivid recall"),
)

STATE_LABELS: Tuple[str, ...] = tuple(s[0] for s in COGNITIVE_STATES)


@dataclass
class Prediction:
    probabilities: np.ndarray
    ranked: List[Tuple[str, float]]
    insight: str

    @property
    def top_label(self) -> str:
        return self.ranked[0][0]

    @property
    def confidence(self) -> float:
        return self.ranked[0][1]


class _MLP:
    """Minimal fully connected network: input → tanh hidden → softmax output."""

    def __init__(self, n_in: int, n_hidden: int, n_out: int, rng: np.random.Generator) -> None:
        self.W1 = rng.normal(0, 1 / np.sqrt(n_in), (n_in, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(0, 1 / np.sqrt(n_hidden), (n_hidden, n_out))
        self.b2 = np.zeros(n_out)

    def forward(self, x: np.ndarray, temperature: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        h = np.tanh(x @ self.W1 + self.b1)
        logits = (h @ self.W2 + self.b2) / temperature
        logits -= logits.max(axis=-1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=-1, keepdims=True)
        return h, p

    def fit(self, x: np.ndarray, y: np.ndarray, epochs: int = 700, lr: float = 0.02,
            l2: float = 1e-4) -> None:
        params = [self.W1, self.b1, self.W2, self.b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        b1, b2, eps = 0.9, 0.999, 1e-8
        n = len(x)
        onehot = np.eye(self.W2.shape[1])[y]
        for t in range(1, epochs + 1):
            h, p = self.forward(x)
            d_logits = (p - onehot) / n
            gW2 = h.T @ d_logits + l2 * self.W2
            gb2 = d_logits.sum(axis=0)
            dh = d_logits @ self.W2.T * (1 - h ** 2)
            gW1 = x.T @ dh + l2 * self.W1
            gb1 = dh.sum(axis=0)
            for i, g in enumerate((gW1, gb1, gW2, gb2)):
                m[i] = b1 * m[i] + (1 - b1) * g
                v[i] = b2 * v[i] + (1 - b2) * g * g
                m_hat = m[i] / (1 - b1 ** t)
                v_hat = v[i] / (1 - b2 ** t)
                params[i] -= lr * m_hat / (np.sqrt(v_hat) + eps)


class CognitivePredictor:
    """Trains (asynchronously) and runs the cognitive state classifier."""

    WINDOW_SECONDS = 4.0
    TEMPERATURE = 3.0

    def __init__(self, fs: int = 256, seed: int = 7, samples_per_state: int = 90) -> None:
        self.fs = fs
        self._seed = seed
        self._samples_per_state = samples_per_state
        self._analyzer = SpectralAnalyzer(fs)
        self._model: Optional[_MLP] = None
        self._mu = np.zeros(5)
        self._sigma = np.ones(5)
        self._smoothed: Optional[np.ndarray] = None
        self.accuracy: float = 0.0
        self.ready = threading.Event()
        self.error: Optional[str] = None

    # ------------------------------------------------------------------ training
    def train_async(self) -> threading.Thread:
        thread = threading.Thread(target=self._train_safe, name="cognitive-model-training", daemon=True)
        thread.start()
        return thread

    def _train_safe(self) -> None:
        try:
            self.train()
        except Exception as exc:  # pragma: no cover - defensive, surfaced in UI
            self.error = str(exc)
            log.exception("Cognitive model training failed")

    def train(self) -> None:
        rng = np.random.default_rng(self._seed)
        gen = EEGSignalGenerator(fs=self.fs, seed=self._seed)
        n_win = int(self.WINDOW_SECONDS * self.fs)
        feats, labels = [], []
        for label_idx, (_, proto, _) in enumerate(COGNITIVE_STATES):
            proto_arr = np.asarray(proto)
            for _ in range(self._samples_per_state):
                weights = rng.dirichlet(proto_arr * 45 + 0.3)
                gen.reset()
                x = gen.synthesize(n_win, weights)
                res = self._analyzer.analyze(x)
                feats.append(self._analyzer.log_features(res.band_power))
                labels.append(label_idx)
        x_all = np.array(feats)
        y_all = np.array(labels)
        self._mu = x_all.mean(axis=0)
        self._sigma = x_all.std(axis=0) + 1e-6
        x_all = (x_all - self._mu) / self._sigma

        order = rng.permutation(len(x_all))
        split = int(len(order) * 0.8)
        tr, te = order[:split], order[split:]
        model = _MLP(5, 24, len(COGNITIVE_STATES), rng)
        model.fit(x_all[tr], y_all[tr])
        _, p_test = model.forward(x_all[te])
        self.accuracy = float((p_test.argmax(axis=1) == y_all[te]).mean())
        self._model = model
        self.ready.set()
        log.info("Cognitive model trained on %d simulated EEG windows (held-out accuracy %.1f%%)",
                 len(x_all), self.accuracy * 100)

    # ------------------------------------------------------------------ inference
    def reset(self) -> None:
        self._smoothed = None

    def predict(self, band_power: np.ndarray, smoothing: float = 0.35) -> Optional[Prediction]:
        if not self.ready.is_set() or self._model is None:
            return None
        x = (self._analyzer.log_features(band_power) - self._mu) / self._sigma
        # A softmax temperature > 1 calibrates the over-confident synthetic-data model.
        _, p = self._model.forward(x[None, :], temperature=self.TEMPERATURE)
        p = p[0]
        if self._smoothed is None:
            self._smoothed = p
        else:
            self._smoothed = self._smoothed * (1 - smoothing) + p * smoothing
        probs = self._smoothed / self._smoothed.sum()
        order = np.argsort(probs)[::-1]
        ranked = [(STATE_LABELS[i], float(probs[i])) for i in order]
        return Prediction(probs, ranked, self._compose_insight(ranked))

    @staticmethod
    def _compose_insight(ranked: List[Tuple[str, float]]) -> str:
        (top, p1), (second, p2) = ranked[0], ranked[1]
        desc = dict((s[0], s[2]) for s in COGNITIVE_STATES)
        if p1 > 0.75:
            certainty = "a strong match for"
        elif p1 > 0.5:
            certainty = "most consistent with"
        else:
            certainty = "ambiguous, leaning towards"
        text = (f"The simulated spectrum is {certainty} <b>{top}</b> ({p1 * 100:.0f}%) – "
                f"{desc[top]}.")
        if p2 > 0.15:
            text += (f" Features of <b>{second}</b> ({p2 * 100:.0f}%) are also present, which is typical "
                     f"while the brain is transitioning between states.")
        return text
