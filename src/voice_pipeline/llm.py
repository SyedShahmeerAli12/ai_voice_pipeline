"""Language model: Groq streaming chat, and turning its tokens into speakable chunks."""

from __future__ import annotations

import re
import threading
from collections.abc import Iterable, Iterator

from groq import Groq

_BOUNDARY = re.compile(r"[.!?;:](?=\s)|\n")
# The first chunk may also end at a comma or dash: shorter means faster first audio.
_FIRST_BOUNDARY = re.compile(r"[.!?;:,](?=\s)|[—–]|\n")
_FIRST_MAX_CHARS = 60
_MARKDOWN = re.compile(r"[*_#`>~]")
_LINK = re.compile(r"\[(.*?)\]\(.*?\)")


class GroqLLM:
    def __init__(self, api_key: str, model: str, temperature: float, max_tokens: int):
        self._client = Groq(api_key=api_key)
        self.model = model
        self._temperature = temperature
        self._max_tokens = max_tokens

    def stream(self, messages: list[dict], cancel: threading.Event) -> Iterator[str]:
        """Yield text deltas. Closes the HTTP stream as soon as `cancel` is set."""
        extra = {}
        if self.model.startswith("openai/gpt-oss"):
            extra = {"reasoning_effort": "low", "include_reasoning": False}
        response = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            stream=True,
            temperature=self._temperature,
            max_completion_tokens=self._max_tokens,
            **extra,
        )
        try:
            for chunk in response:
                if cancel.is_set():
                    return
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        finally:
            response.close()


def speakable_chunks(tokens: Iterable[str], min_chars: int = 12) -> Iterator[str]:
    """Group streamed tokens into sentences so TTS can start before the LLM finishes.

    Boundaries count only after `min_chars` ("Sure." merges with what follows).
    The first chunk may break at a comma or dash, or at a space after 60
    characters, because a short first chunk directly cuts time to first audio.
    """
    buf = ""
    first = True
    for tok in tokens:
        buf += tok
        while True:
            pattern = _FIRST_BOUNDARY if first else _BOUNDARY
            m = next((m for m in pattern.finditer(buf) if m.end() >= min_chars), None)
            if m is not None:
                cut = m.end()
            elif first and len(buf) > _FIRST_MAX_CHARS and " " in buf[min_chars:]:
                cut = buf.rindex(" ")
            else:
                break
            chunk, buf = buf[:cut].strip(), buf[cut:].lstrip()
            if chunk:
                first = False
                yield chunk
    if buf.strip():
        yield buf.strip()


def clean_for_speech(text: str) -> str:
    text = text.replace(" ", " ").replace(" ", " ")
    return _MARKDOWN.sub("", _LINK.sub(r"\1", text)).strip()
