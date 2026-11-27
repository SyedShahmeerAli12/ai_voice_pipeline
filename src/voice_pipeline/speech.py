"""Speech in and out: Moonshine streaming STT and Kokoro TTS, plus transcript cleanup."""

from __future__ import annotations

import logging
import queue
import re
import threading
from concurrent.futures import Future
from pathlib import Path

import numpy as np
from kokoro_onnx import Kokoro
from moonshine_voice import ModelArch, Transcriber, get_model_for_language

log = logging.getLogger(__name__)

TTS_SAMPLE_RATE = 24_000

# Short words a listener says while the other person talks: not a real turn.
# Stored normalised: lowercase, punctuation and hyphens turned into single spaces.
BACKCHANNEL_WORDS = frozenset(
    "mm mhm mmhmm hmm huh ah oh uh um yeah yep yes ok okay right sure".split() + ["mm hmm", "uh huh", "i see", "got it"]
)
_SENTENCE = re.compile(r"[^.!?]+[.!?]*")


def remove_repetitions(text: str) -> str:
    """Drop decoder loops such as "what to say. I don't know what to say. I don't know"."""
    kept: list[str] = []
    for s in (s.strip() for s in _SENTENCE.findall(text)):
        if not s:
            continue
        core = s.rstrip(".!?").lower()
        if kept and core and core in kept[-1].lower():
            continue
        kept.append(s)
    return " ".join(kept)


def is_backchannel(text: str) -> bool:
    t = " ".join(re.sub(r"[^\w']+", " ", text.lower()).split())
    return t == "" or t in BACKCHANNEL_WORDS


def ends_sentence(text: str) -> bool:
    return text.rstrip().endswith((".", "?", "!"))


class StreamingSTT:
    """Moonshine Medium Streaming (MIT, 245M params) on a worker thread.

    Audio is fed while the user is still talking, so at the end of the turn
    only the tail needs decoding. `partial_text` is the live transcript.
    """

    def __init__(self, models_dir: Path):
        model_path, arch = get_model_for_language(
            "en", ModelArch.MEDIUM_STREAMING, cache_root=models_dir, on_progress=lambda *_: None
        )
        self._transcriber = Transcriber(model_path, arch, update_interval=0.3)
        self._commands: queue.Queue = queue.Queue()
        self._lines: dict[int, str] = {}
        threading.Thread(target=self._worker, name="stt", daemon=True).start()

    @property
    def partial_text(self) -> str:
        return " ".join(t for _, t in sorted(self._lines.items()) if t).strip()

    def begin(self) -> None:
        self._commands.put(("begin", None))

    def feed(self, audio: np.ndarray) -> None:
        self._commands.put(("audio", audio))

    def finish(self) -> Future[str]:
        result: Future[str] = Future()
        self._commands.put(("finish", result))
        return result

    def cancel(self) -> None:
        self._commands.put(("cancel", None))

    def _on_event(self, event) -> None:
        line = getattr(event, "line", None)
        if line is not None and line.text is not None:
            self._lines[line.line_id] = line.text.strip()

    def _worker(self) -> None:
        stream = None
        while True:
            cmd, arg = self._commands.get()
            try:
                if cmd == "begin":
                    if stream is not None:
                        stream.close()
                    self._lines = {}
                    stream = self._transcriber.create_stream()
                    stream.add_listener(self._on_event)
                    stream.start()
                elif cmd == "audio" and stream is not None:
                    stream.add_audio(arg.tolist(), 16_000)
                elif cmd == "finish":
                    text = ""
                    if stream is not None:
                        transcript = stream.stop()
                        if transcript is not None:
                            text = " ".join(line.text.strip() for line in transcript.lines if line.text)
                        stream.close()
                        stream = None
                    arg.set_result(remove_repetitions(text.strip()))
                elif cmd == "cancel" and stream is not None:
                    stream.stop()
                    stream.close()
                    stream = None
            except Exception as exc:
                log.exception("STT worker error")
                if cmd == "finish" and not arg.done():
                    arg.set_exception(exc)
                stream = None


class KokoroTTS:
    """Kokoro 82M (Apache 2.0) via kokoro-onnx, int8 on CPU. Returns 24 kHz float32."""

    def __init__(self, model_path: Path, voices_path: Path, voice: str, speed: float = 1.0):
        self._kokoro = Kokoro(str(model_path), str(voices_path))
        self.voice = voice
        self.speed = speed

    def synthesize(self, text: str) -> np.ndarray:
        samples, sr = self._kokoro.create(text, voice=self.voice, speed=self.speed, lang="en-us")
        if sr != TTS_SAMPLE_RATE:
            raise RuntimeError(f"Kokoro returned {sr} Hz, expected {TTS_SAMPLE_RATE}")
        return np.asarray(samples, dtype=np.float32)
