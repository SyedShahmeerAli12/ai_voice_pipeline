"""Runtime settings, read once from the environment and an optional .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv(usecwd=True))


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _float(name: str, default: float) -> float:
    return float(_env(name, str(default)))


def _int(name: str, default: int) -> int:
    return int(_env(name, str(default)))


def _opt_int(name: str) -> int | None:
    value = _env(name)
    return int(value) if value else None


def _bool(name: str, default: bool) -> bool:
    return _env(name, "1" if default else "0").lower() in {"1", "true", "yes", "on"}


DEFAULT_SYSTEM_PROMPT = (
    "You are a friendly, helpful voice assistant. Your replies are spoken aloud, so keep "
    "them short and conversational: one to three sentences unless asked for detail. Never "
    "use markdown, lists, emojis or code. Write numbers and symbols the way they are spoken."
)


@dataclass(frozen=True)
class Settings:
    # LLM (the only cloud dependency)
    groq_api_key: str = field(default_factory=lambda: _env("GROQ_API_KEY"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "openai/gpt-oss-120b"))
    llm_max_tokens: int = field(default_factory=lambda: _int("LLM_MAX_TOKENS", 400))
    llm_temperature: float = field(default_factory=lambda: _float("LLM_TEMPERATURE", 0.7))
    max_history_messages: int = 20
    system_prompt: str = field(default_factory=lambda: _env("SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT))

    # TTS
    tts_voice: str = field(default_factory=lambda: _env("TTS_VOICE", "af_heart"))
    tts_speed: float = field(default_factory=lambda: _float("TTS_SPEED", 1.0))

    # VAD: hysteresis so soft syllables don't split a sentence
    vad_on: float = field(default_factory=lambda: _float("VAD_ON", 0.5))
    vad_off: float = field(default_factory=lambda: _float("VAD_OFF", 0.35))
    min_speech_s: float = 0.10
    preroll_s: float = 0.5

    # End of turn
    eot_threshold: float = field(default_factory=lambda: _float("EOT_THRESHOLD", 0.5))
    eot_check_silences_s: tuple[float, ...] = (0.25, 0.5, 0.8)
    eot_max_silence_s: float = field(default_factory=lambda: _float("EOT_MAX_SILENCE", 1.2))

    # Interruption
    barge_in: bool = field(default_factory=lambda: _bool("BARGE_IN", True))
    floor_threshold: float = field(default_factory=lambda: _float("FLOOR_THRESHOLD", 0.7))
    min_interrupt_s: float = 0.15
    backstop_interrupt_s: float = 1.2
    false_interruption_timeout_s: float = 2.0
    echo_tail_s: float = 0.3

    # Devices and storage
    input_device: int | None = field(default_factory=lambda: _opt_int("INPUT_DEVICE"))
    output_device: int | None = field(default_factory=lambda: _opt_int("OUTPUT_DEVICE"))
    models_dir: Path = field(default_factory=lambda: Path(_env("MODELS_DIR", "models")).resolve())

    # Model locations inside models_dir
    @property
    def silero_path(self) -> Path:
        return self.models_dir / "silero" / "silero_vad.onnx"

    @property
    def smart_turn_path(self) -> Path:
        return self.models_dir / "smart-turn-v3" / "smart-turn-v3.2-cpu.onnx"

    @property
    def backchannel_dir(self) -> Path:
        return self.models_dir / "backchannel-detector"

    @property
    def kokoro_model(self) -> Path:
        return self.models_dir / "kokoro" / "kokoro-v1.0.int8.onnx"

    @property
    def kokoro_voices(self) -> Path:
        return self.models_dir / "kokoro" / "voices-v1.0.bin"

    @property
    def moonshine_dir(self) -> Path:
        return self.models_dir / "moonshine"

    def validate(self) -> None:
        if not self.groq_api_key:
            raise SystemExit("GROQ_API_KEY is not set. Add it to your .env file.")
        missing = [p for p in (self.silero_path, self.smart_turn_path, self.kokoro_model) if not p.exists()]
        if missing:
            raise SystemExit(f"Models missing in {self.models_dir}. Run:  voiceagent download")
