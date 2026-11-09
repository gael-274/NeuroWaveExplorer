"""
Voice narration.

The narrator speaks the explanation for each brainwave state in a background
thread so the UI never blocks.  Backends are tried in this order:

1. A native command-line synthesiser that can be interrupted instantly:
   ``say`` (macOS), ``espeak-ng`` / ``espeak`` (Linux) or Windows SAPI via
   PowerShell.
2. ``pyttsx3`` (cross-platform Python wrapper) – interrupted at sentence
   boundaries.

If no backend is present, narration degrades gracefully to on-screen captions
only.  Captions are always emitted through the :attr:`Narrator.caption`
signal, so the UI shows subtitles regardless of audio availability.
"""

from __future__ import annotations

import logging
import queue
import re
import shutil
import subprocess
import sys
import threading
from typing import List, Optional

from PyQt6.QtCore import QObject, pyqtSignal

log = logging.getLogger("neurowave.narrator")


def _detect_cli() -> Optional[List[str]]:
    if sys.platform == "darwin" and shutil.which("say"):
        return ["say", "-r", "185"]
    for exe in ("espeak-ng", "espeak"):
        if shutil.which(exe):
            return [exe, "-s", "160", "-p", "40"]
    if sys.platform.startswith("win") and shutil.which("powershell"):
        return ["powershell", "-NoProfile", "-Command"]
    return None


class Narrator(QObject):
    """Asynchronous text-to-speech with captions and instant interruption."""

    caption = pyqtSignal(str)          # sentence currently being spoken ("" when finished)
    speaking_changed = pyqtSignal(bool)

    def __init__(self) -> None:
        super().__init__()
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue()
        self._generation = 0
        self._process: Optional[subprocess.Popen] = None
        self._cli = _detect_cli()
        self._pyttsx3 = None
        self.enabled = True
        self.backend = "captions only"
        if self._cli:
            self.backend = self._cli[0]
        else:
            try:  # pragma: no cover - depends on host
                import pyttsx3  # noqa: F401
                self.backend = "pyttsx3"
            except Exception:
                pass
        self._thread = threading.Thread(target=self._worker, name="narrator", daemon=True)
        self._thread.start()
        log.info("Narration backend: %s", self.backend)

    @property
    def has_voice(self) -> bool:
        return self.backend != "captions only"

    # ------------------------------------------------------------------ API
    def speak(self, text: str) -> None:
        """Interrupt any current narration and speak ``text``."""
        self.stop()
        self._queue.put(text)

    def stop(self) -> None:
        self._generation += 1
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        proc = self._process
        if proc and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass

    def shutdown(self) -> None:
        self.stop()
        self._queue.put(None)

    # ------------------------------------------------------------------ worker
    def _worker(self) -> None:
        while True:
            text = self._queue.get()
            if text is None:
                return
            generation = self._generation
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
            self.speaking_changed.emit(True)
            for sentence in sentences:
                if generation != self._generation:
                    break
                self.caption.emit(sentence)
                self._say(sentence)
            if generation == self._generation:
                self.caption.emit("")
            self.speaking_changed.emit(False)

    def _say(self, sentence: str) -> None:
        if not self.enabled or self.backend == "captions only":
            # Approximate natural reading time so captions remain readable.
            threading.Event().wait(min(6.0, 0.9 + len(sentence) * 0.055))
            return
        try:
            if self._cli:
                if self._cli[0] == "powershell":
                    safe = sentence.replace("'", "''")
                    cmd = self._cli + [
                        "Add-Type -AssemblyName System.Speech; "
                        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                        f"$s.Speak('{safe}')"]
                else:
                    cmd = self._cli + [sentence]
                self._process = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                                                 stderr=subprocess.DEVNULL)
                self._process.wait()
            else:  # pragma: no cover - pyttsx3 path
                if self._pyttsx3 is None:
                    import pyttsx3
                    self._pyttsx3 = pyttsx3.init()
                    self._pyttsx3.setProperty("rate", 170)
                self._pyttsx3.say(sentence)
                self._pyttsx3.runAndWait()
        except Exception as exc:  # pragma: no cover - host dependent
            log.warning("Narration backend failed (%s); falling back to captions", exc)
            self.backend = "captions only"
            self._cli = None
