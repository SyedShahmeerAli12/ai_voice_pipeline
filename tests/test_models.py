"""Each model on its own, fed synthetic speech."""

from __future__ import annotations

import time

import numpy as np
import pytest

pytestmark = pytest.mark.models


def test_vad_separates_speech_from_silence(settings, say):
    from voice_pipeline.detectors import SileroVAD

    vad = SileroVAD(settings.silero_path)

    def voiced_ratio(audio: np.ndarray) -> float:
        vad.reset()
        n = len(audio) // vad.CHUNK
        return sum(vad(audio[i * vad.CHUNK : (i + 1) * vad.CHUNK]) > 0.5 for i in range(n)) / n

    assert voiced_ratio(np.zeros(16_000, np.float32)) == 0
    assert voiced_ratio(say("Can you tell me what the weather will be like tomorrow?")) > 0.6


def test_stt_transcribes_streamed_audio(settings, say):
    from voice_pipeline.speech import StreamingSTT

    stt = StreamingSTT(settings.moonshine_dir)
    audio = say("Can you tell me what the weather will be like tomorrow?")
    stt.begin()
    for i in range(0, len(audio), 512):
        stt.feed(audio[i : i + 512])
    text = stt.finish().result(timeout=60).lower()
    assert "weather" in text and "tomorrow" in text


def test_smart_turn_scores_complete_question_high(settings, say):
    from voice_pipeline.detectors import SmartTurn

    turn = SmartTurn(settings.smart_turn_path)
    audio = np.concatenate([say("Can you tell me what the weather will be like tomorrow?"), np.zeros(3200, np.float32)])
    turn.predict(audio)  # warm up
    t = time.perf_counter()
    p = turn.predict(audio)
    assert p > 0.5
    assert time.perf_counter() - t < 0.5


def _floor_vs_backchannel(settings, audio: np.ndarray) -> tuple[float, float]:
    from voice_pipeline.detectors import BackchannelDetector

    bc = BackchannelDetector(settings.backchannel_dir)
    agent_talking = lambda _t: np.array([1, 0.4, 0.2, 0, 0, 0, 0, 0], np.float32)  # noqa: E731
    bc.push(np.zeros(16_000, np.float32), 0.0, agent_talking)
    frames = bc.push(np.concatenate([audio, np.zeros(8000, np.float32)]), 0.0, agent_talking)
    return max(f.p_floor for f in frames), max(f.p_backchannel for f in frames)


def test_interruption_model_detects_floor_take(settings, say):
    floor, _ = _floor_vs_backchannel(settings, say("Wait, wait, stop. That is not what I asked."))
    assert floor > 0.7


def test_interruption_model_detects_backchannel(settings, say):
    floor, backchannel = _floor_vs_backchannel(settings, say("Yeah."))
    assert backchannel > 0.7 and floor < 0.5
