"""
Cognitive state inference – a small neural network trained on simulated EEG.

At start-up (in a separate process, so the GUI thread never competes with it
for the GIL) the predictor:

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
import multiprocessing as mp
import threading
from dataclasses import dataclass
from multiprocessing.connection import Connection
from typing import Dict, List, Optional, Tuple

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

    @classmethod
    def from_weights(cls, W1: np.ndarray, b1: np.ndarray, W2: np.ndarray, b2: np.ndarray) -> "_MLP":
        """Rebuild a trained network from its weight arrays."""
        model = cls.__new__(cls)
        model.W1, model.b1, model.W2, model.b2 = W1, b1, W2, b2
        return model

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


WINDOW_SECONDS = 4.0


def train_model(fs: int, seed: int, samples_per_state: int) -> Dict[str, object]:
    """Synthesise the training set and fit the MLP; returns plain, picklable arrays.

    A module-level function so a ``spawn``-started process (the only start method
    on Windows) can import and run it without any Qt state.
    """
    analyzer = SpectralAnalyzer(fs)
    rng = np.random.default_rng(seed)
    gen = EEGSignalGenerator(fs=fs, seed=seed)
    n_win = int(WINDOW_SECONDS * fs)
    feats, labels = [], []
    for label_idx, (_, proto, _) in enumerate(COGNITIVE_STATES):
        proto_arr = np.asarray(proto)
        for _ in range(samples_per_state):
            weights = rng.dirichlet(proto_arr * 45 + 0.3)
            gen.reset()
            x = gen.synthesize(n_win, weights)
            res = analyzer.analyze(x)
            feats.append(analyzer.log_features(res.band_power))
            labels.append(label_idx)
    x_all = np.array(feats)
    y_all = np.array(labels)
    mu = x_all.mean(axis=0)
    sigma = x_all.std(axis=0) + 1e-6
    x_all = (x_all - mu) / sigma

    order = rng.permutation(len(x_all))
    split = int(len(order) * 0.8)
    tr, te = order[:split], order[split:]
    model = _MLP(5, 24, len(COGNITIVE_STATES), rng)
    model.fit(x_all[tr], y_all[tr])
    _, p_test = model.forward(x_all[te])
    return {"W1": model.W1, "b1": model.b1, "W2": model.W2, "b2": model.b2, "mu": mu, "sigma": sigma,
            "accuracy": float((p_test.argmax(axis=1) == y_all[te]).mean()), "windows": len(x_all)}


def _training_process(conn: Connection, fs: int, seed: int, samples_per_state: int) -> None:
    """Entry point of the training process: send ``("ok", result)`` or ``("error", message)``."""
    try:
        conn.send(("ok", train_model(fs, seed, samples_per_state)))
    except Exception as exc:  # surfaced in the UI by the parent
        conn.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        conn.close()


class CognitivePredictor:
    """Trains (in a separate process) and runs the cognitive state classifier."""

    WINDOW_SECONDS = WINDOW_SECONDS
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
        self._process: Optional[mp.process.BaseProcess] = None
        self.accuracy: float = 0.0
        self.ready = threading.Event()
        self.error: Optional[str] = None

    # ------------------------------------------------------------------ training
    def train_async(self) -> threading.Thread:
        """Train in a child process; a daemon thread waits for the result and installs it.

        Training is CPU-bound Python/NumPy work.  In a thread it holds the GIL for
        most of 15–25 s and starves the GUI thread; a separate process does not.
        The waiting thread blocks in ``recv`` with the GIL released.
        """
        ctx = mp.get_context("spawn")
        parent, child = ctx.Pipe(duplex=False)
        self._process = ctx.Process(target=_training_process, name="cognitive-model-training",
                                    args=(child, self.fs, self._seed, self._samples_per_state), daemon=True)
        self._process.start()
        child.close()  # the parent keeps only its end, so recv() sees EOF if the child dies
        thread = threading.Thread(target=self._receive, args=(parent,), name="cognitive-model-receiver",
                                  daemon=True)
        thread.start()
        return thread

    def _receive(self, conn: Connection) -> None:
        try:
            status, payload = conn.recv()
        except (EOFError, OSError):
            status, payload = "error", "training process exited before sending a model"
        finally:
            conn.close()
        if status == "ok":
            self._install(payload)
        else:
            self.error = str(payload)
            log.error("Cognitive model training failed: %s", payload)

    def stop_training(self) -> None:
        """Terminate the training process if it is still running (called on exit)."""
        if self._process is not None and self._process.is_alive():
            self._process.terminate()
            self._process.join(1.0)

    def train(self) -> None:
        """Train synchronously in this process."""
        self._install(train_model(self.fs, self._seed, self._samples_per_state))

    def _install(self, result: Dict[str, object]) -> None:
        self._mu, self._sigma = result["mu"], result["sigma"]
        self.accuracy = float(result["accuracy"])
        self._model = _MLP.from_weights(*(result[k] for k in ("W1", "b1", "W2", "b2")))
        self.ready.set()
        log.info("Cognitive model trained on %d simulated EEG windows (held-out accuracy %.1f%%)",
                 result["windows"], self.accuracy * 100)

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
