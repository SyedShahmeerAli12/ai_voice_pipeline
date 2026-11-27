"""Audio I/O: microphone capture and an interruptible speaker.

The speaker plays a queue of segments (one per sentence) from the sounddevice
callback. It can pause, resume or clear within one 20 ms block, records when
each segment started (so history only contains what the user really heard),
and exposes the bot state features the interruption model needs.
"""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np
import sounddevice as sd

MIC_RATE = 16_000
MIC_BLOCK = 512  # 32 ms, exactly one Silero VAD frame
SPEAKER_RATE = 24_000
SPEAKER_BLOCK = 480  # 20 ms


class Microphone:
    def __init__(self, device: int | None = None):
        self._queue: queue.Queue[tuple[np.ndarray, float]] = queue.Queue()
        self._stream = sd.InputStream(
            samplerate=MIC_RATE,
            channels=1,
            dtype="float32",
            blocksize=MIC_BLOCK,
            device=device,
            callback=self._on_audio,
        )

    def _on_audio(self, indata, frames, time_info, status) -> None:
        self._queue.put((indata[:, 0].copy(), time.monotonic()))

    def start(self) -> None:
        self._stream.start()

    def read(self) -> tuple[np.ndarray, float]:
        """Block until the next chunk; returns (audio, capture time)."""
        return self._queue.get()

    def drain(self) -> None:
        while not self._queue.empty():
            self._queue.get_nowait()


@dataclass
class _Segment:
    seg_id: int
    audio: np.ndarray
    pos: int = 0


class Speaker:
    def __init__(self, device: int | None = None):
        self._lock = threading.Lock()
        self._segments: deque[_Segment] = deque()
        self._paused = False
        self._next_id = 0
        self.started_at: dict[int, float] = {}

        # Bot state, read by the interruption model.
        self.speaking = False
        self.turn_onset: float | None = None
        self.last_pause_end: float | None = None
        self.stopped_at: float | None = None

        self._stream = sd.OutputStream(
            samplerate=SPEAKER_RATE,
            channels=1,
            dtype="float32",
            blocksize=SPEAKER_BLOCK,
            device=device,
            callback=self._on_audio,
        )

    def start(self) -> None:
        self._stream.start()

    # Control, called from agent threads.

    def begin_turn(self) -> None:
        with self._lock:
            self.turn_onset = None

    def enqueue(self, audio: np.ndarray) -> int:
        with self._lock:
            seg_id = self._next_id
            self._next_id += 1
            self._segments.append(_Segment(seg_id, audio))
            return seg_id

    def pause(self) -> None:
        with self._lock:
            self._paused = True

    def resume(self) -> None:
        with self._lock:
            self._paused = False

    def clear(self) -> None:
        with self._lock:
            self._segments.clear()
            self._paused = False

    @property
    def busy(self) -> bool:
        with self._lock:
            return bool(self._segments)

    def bot_state(self, t: float) -> np.ndarray:
        """Eight features describing the agent's speech at time t."""

        def since(x: float | None) -> float:
            return 1.0 if x is None else min(max(t - x, 0.0), 5.0) / 5.0

        speaking = self.speaking
        return np.array(
            [
                1.0 if speaking else 0.0,
                since(self.turn_onset),
                since(self.last_pause_end),
                0.0 if speaking else since(self.stopped_at),
                0.0,
                0.0,
                0.0,
                0.0,
            ],
            dtype=np.float32,
        )

    # Audio thread.

    def _on_audio(self, outdata, frames, time_info, status) -> None:
        out = outdata[:, 0]
        out.fill(0)
        now = time.monotonic()
        filled = 0
        with self._lock:
            while not self._paused and filled < frames and self._segments:
                seg = self._segments[0]
                if seg.pos == 0:
                    self.started_at.setdefault(seg.seg_id, now)
                n = min(frames - filled, len(seg.audio) - seg.pos)
                out[filled : filled + n] = seg.audio[seg.pos : seg.pos + n]
                seg.pos += n
                filled += n
                if seg.pos >= len(seg.audio):
                    self._segments.popleft()
            self._update_bot_state(filled > 0, now)

    def _update_bot_state(self, playing: bool, now: float) -> None:
        if playing and not self.speaking:
            if self.turn_onset is None:
                self.turn_onset = now
                self.last_pause_end = now
            elif self.stopped_at is not None and now - self.stopped_at >= 0.2:
                self.last_pause_end = now
            self.speaking = True
        elif not playing and self.speaking:
            self.speaking = False
            self.stopped_at = now


def list_devices() -> str:
    return str(sd.query_devices())
