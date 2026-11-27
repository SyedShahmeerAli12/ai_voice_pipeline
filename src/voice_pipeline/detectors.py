"""Audio classifiers that run on every microphone chunk, all ONNX on CPU.

SileroVAD            is anyone speaking?                 (32 ms frames)
SmartTurn            has the user finished their turn?   (last 8 s of the turn)
BackchannelDetector  "mm hmm" or a real interruption?    (40 ms chunks, while the agent talks)
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from transformers import WhisperFeatureExtractor

SAMPLE_RATE = 16_000


def _session(path: Path, threads: int = 1) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = threads
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


class SileroVAD:
    """Silero VAD v5 (MIT). 512 samples in, P(speech) out.

    The model is an LSTM: it carries `state` between calls, and v5 also expects
    the last 64 samples of the previous chunk prepended as context.
    """

    CHUNK = 512
    _CONTEXT = 64

    def __init__(self, model_path: Path):
        self._session = _session(model_path)
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self._CONTEXT), dtype=np.float32)

    def __call__(self, chunk: np.ndarray) -> float:
        if chunk.shape[-1] != self.CHUNK:
            raise ValueError(f"Silero VAD needs {self.CHUNK} samples, got {chunk.shape[-1]}")
        x = np.concatenate([self._context, chunk.reshape(1, -1).astype(np.float32)], axis=1)
        prob, self._state = self._session.run(None, {"input": x, "state": self._state, "sr": self._sr})
        self._context = x[:, -self._CONTEXT :]
        return float(prob[0, 0])


class SmartTurn:
    """Pipecat Smart Turn v3.2 (BSD 2 Clause): P(the user finished their turn).

    Whisper Tiny encoder plus a linear head. It hears intonation and wording,
    so "my number is ... uh" scores low while "what's your name?" scores high.
    """

    MAX_SAMPLES = 8 * SAMPLE_RATE

    def __init__(self, model_path: Path):
        self._session = _session(model_path)
        self._features = WhisperFeatureExtractor(chunk_length=8)

    def predict(self, audio: np.ndarray) -> float:
        audio = audio[-self.MAX_SAMPLES :].astype(np.float32)
        # Trained with speech at the end of the window: left pad short turns.
        if len(audio) < self.MAX_SAMPLES:
            audio = np.concatenate([np.zeros(self.MAX_SAMPLES - len(audio), np.float32), audio])
        feats = self._features(
            audio,
            sampling_rate=SAMPLE_RATE,
            return_tensors="np",
            padding="max_length",
            max_length=self.MAX_SAMPLES,
            truncation=True,
            do_normalize=True,
        ).input_features.astype(np.float32)
        out = float(self._session.run(None, {"input_features": feats})[0][0][0])
        return out if 0.0 <= out <= 1.0 else float(1 / (1 + np.exp(-out)))


@dataclass(frozen=True)
class Frame:
    """One 20 ms decision from the backchannel detector."""

    p_backchannel: float  # continuer + assessment: keep talking
    p_floor: float  # negative + floor take: stop
    p_voice: float


BotStateFn = Callable[[float], np.ndarray]


class BackchannelDetector:
    """Pipecat backchannel detector (BSD 2 Clause), streaming.

    Inputs per 40 ms chunk: 640 samples, bot_state [1, 2, 8] for its two 20 ms
    frames (speaking, seconds since onset / last pause / stop, each clipped
    to 5 s and divided by 5, filler flag, padding), and recurrent caches.
    Output intent is a softmax over continuer, assessment, negative,
    floor_take and non_speech.
    """

    CHUNK = 640
    FRAME_S = 0.02

    def __init__(self, model_dir: Path):
        meta = json.loads((model_dir / "model.json").read_text())
        if meta["chunk_samples"] != self.CHUNK:
            raise ValueError(f"unexpected chunk size {meta['chunk_samples']}")
        self._session = _session(model_dir / "backchannel-fp32.onnx")
        self._state_names: list[str] = meta["state_names"]
        self._shapes = {i.name: i.shape for i in self._session.get_inputs()}
        self._outputs = ["intent", "vad"] + [f"{n}_out" for n in self._state_names]
        self._pending = np.zeros(0, dtype=np.float32)
        self.reset()

    def reset(self) -> None:
        self._states = {n: np.zeros(self._shapes[n], dtype=np.float32) for n in self._state_names}

    def push(self, audio: np.ndarray, t_end: float, bot_state: BotStateFn) -> list[Frame]:
        """Feed any amount of audio ending at time t_end; returns a Frame per 20 ms."""
        self._pending = np.concatenate([self._pending, audio.astype(np.float32)])
        n_chunks = len(self._pending) // self.CHUNK
        frames: list[Frame] = []
        for i in range(n_chunks):
            chunk = self._pending[i * self.CHUNK : (i + 1) * self.CHUNK].reshape(1, self.CHUNK)
            t0 = t_end - (len(self._pending) - i * self.CHUNK) / SAMPLE_RATE
            state = np.stack([bot_state(t0), bot_state(t0 + self.FRAME_S)])[None].astype(np.float32)
            out = self._session.run(self._outputs, {"chunk": chunk, "bot_state": state, **self._states})
            intent, vad = out[0][0], out[1][0]
            self._states = dict(zip(self._state_names, out[2:], strict=True))
            frames.extend(
                Frame(
                    p_backchannel=float(intent[f, 0] + intent[f, 1]),
                    p_floor=float(intent[f, 2] + intent[f, 3]),
                    p_voice=float(vad[f]),
                )
                for f in range(intent.shape[0])
            )
        self._pending = self._pending[n_chunks * self.CHUNK :]
        return frames
