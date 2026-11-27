"""Full conversation through the real pipeline, without a microphone or speakers.

A scripted user is played into a fake microphone in real time, the agent's
audio is consumed by a fake speaker in real time, and the user barges in while
the agent is answering. Exercises VAD, STT, Smart Turn, Groq, Kokoro, the
backchannel detector and the interruption logic together.
"""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest
import sounddevice as sd

pytestmark = pytest.mark.e2e

RUN_SECONDS = 30


class _FakeInput:
    timeline = np.zeros(0, np.float32)

    def __init__(self, samplerate, channels, dtype, blocksize, device, callback):
        self._cb, self._block = callback, blocksize

    def start(self):
        def loop():
            pos, t0 = 0, time.monotonic()
            while True:
                chunk = _FakeInput.timeline[pos : pos + self._block]
                chunk = np.pad(chunk, (0, self._block - len(chunk)))
                self._cb(chunk.reshape(-1, 1), self._block, None, None)
                pos += self._block
                time.sleep(max(0.0, t0 + pos / 16_000 - time.monotonic()))

        threading.Thread(target=loop, daemon=True).start()


class _FakeOutput:
    def __init__(self, samplerate, channels, dtype, blocksize, device, callback):
        self._cb, self._block, self._rate = callback, blocksize, samplerate

    def start(self):
        def loop():
            out, n, t0 = np.zeros((self._block, 1), np.float32), 0, time.monotonic()
            while True:
                self._cb(out, self._block, None, None)
                n += 1
                time.sleep(max(0.0, t0 + n * self._block / self._rate - time.monotonic()))

        threading.Thread(target=loop, daemon=True).start()


def test_conversation_with_interruption(settings, say, monkeypatch):
    if not settings.groq_api_key:
        pytest.skip("GROQ_API_KEY not set")
    monkeypatch.setattr(sd, "InputStream", _FakeInput)
    monkeypatch.setattr(sd, "OutputStream", _FakeOutput)
    from voice_pipeline.agent import VoiceAgent

    question = say("Can you explain how a rainbow forms?")
    barge_in = say("Wait, stop. Just tell me what colors it has.")
    timeline = np.zeros(RUN_SECONDS * 16_000, np.float32)
    timeline[16_000 : 16_000 + len(question)] = question
    _FakeInput.timeline = timeline

    agent = VoiceAgent(settings)
    start = time.monotonic()

    def interrupt_when_agent_talks():
        while not agent.speaker.speaking:
            time.sleep(0.01)
        time.sleep(1.2)
        at = int((time.monotonic() - start + 0.05) * 16_000)
        timeline[at : at + len(barge_in)] = barge_in

    threading.Thread(target=interrupt_when_agent_talks, daemon=True).start()
    threading.Thread(target=agent.run, daemon=True).start()

    deadline = time.monotonic() + RUN_SECONDS
    while time.monotonic() < deadline:
        finished = [t for t in agent.metrics.turns if not t.interrupted]
        if agent.metrics.interruptions and finished:
            break
        time.sleep(0.2)

    print(agent.metrics.summary())
    roles = [(m["role"], m["content"]) for m in agent.history]
    print(*roles, sep="\n")

    # 1. the first question was heard and answered, then interrupted
    assert "rainbow" in roles[0][1].lower()
    assert agent.metrics.interruptions >= 1
    assert agent.metrics.interruption_delays[0] < 0.6
    # 2. history keeps only what was heard, marked as interrupted
    assert any(r == "assistant" and "[interrupted by user]" in c for r, c in roles)
    # 3. the follow up was answered completely
    assert "color" in " ".join(c.lower() for r, c in roles if r == "user")
    assert roles[-1][0] == "assistant" and "[interrupted" not in roles[-1][1]
    # 4. latency was measured (loose bound: this test shares the CPU with the fake user)
    stages = [t.stages() for t in agent.metrics.turns if not t.interrupted][0]
    assert 0 < stages["e2e"] < 10
