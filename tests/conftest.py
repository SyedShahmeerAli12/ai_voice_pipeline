from __future__ import annotations

import numpy as np
import pytest

from voice_pipeline.config import Settings


@pytest.fixture(scope="session")
def settings() -> Settings:
    s = Settings()
    if not s.kokoro_model.exists():
        pytest.skip("models not downloaded (run: voiceagent download)")
    return s


@pytest.fixture(scope="session")
def tts(settings):
    from voice_pipeline.speech import KokoroTTS

    return KokoroTTS(settings.kokoro_model, settings.kokoro_voices, "am_michael")


@pytest.fixture(scope="session")
def say(tts):
    """Synthesize test speech at 16 kHz, like a microphone would capture it."""

    def _say(text: str) -> np.ndarray:
        audio = tts.synthesize(text)
        n = int(len(audio) * 2 / 3)
        return np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)

    return _say
