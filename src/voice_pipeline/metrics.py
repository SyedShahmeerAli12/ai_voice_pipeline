"""Latency + interruption metrics, per turn and for the whole session.

Timeline of one turn (all times from time.monotonic()):

  user_stopped ── eot_decided ── stt_done ── llm_first_token ── first_sentence
       │  end-of-turn wait  │ STT final │     LLM TTFT     │
                                                        first_audio ── playback_start
                                                        │  TTS TTFB │  queue │
  e2e latency = playback_start - user_stopped   (what the user actually feels)
"""

from __future__ import annotations

import logging
import statistics
from dataclasses import dataclass, field

log = logging.getLogger(__name__)


@dataclass
class TurnMetrics:
    user_stopped: float
    eot_decided: float = 0.0
    eot_prob: float = 0.0
    stt_done: float = 0.0
    llm_first_token: float = 0.0
    first_sentence: float = 0.0
    first_audio: float = 0.0
    playback_start: float = 0.0
    interrupted: bool = False

    def stages(self) -> dict[str, float]:
        s = {
            "end_of_turn": self.eot_decided - self.user_stopped,
            "stt_final": self.stt_done - self.eot_decided,
            "llm_ttft": self.llm_first_token - self.stt_done,
            "tts_ttfb": self.first_audio - self.first_sentence,
            "e2e": self.playback_start - self.user_stopped,
        }
        return {k: v for k, v in s.items() if v >= 0 and self.playback_start}


@dataclass
class SessionMetrics:
    turns: list[TurnMetrics] = field(default_factory=list)
    interruptions: int = 0
    interruption_delays: list[float] = field(default_factory=list)  # speech start -> agent silenced
    backchannels_ignored: int = 0
    false_interruptions: int = 0

    def record_turn(self, m: TurnMetrics) -> None:
        self.turns.append(m)
        st = m.stages()
        if not st:
            return
        log.info(
            "end-of-turn %4.0fms (p=%.2f) | stt %4.0fms | llm ttft %4.0fms | tts ttfb %4.0fms | E2E %4.0fms%s",
            st.get("end_of_turn", 0) * 1e3,
            m.eot_prob,
            st.get("stt_final", 0) * 1e3,
            st.get("llm_ttft", 0) * 1e3,
            st.get("tts_ttfb", 0) * 1e3,
            st.get("e2e", 0) * 1e3,
            "  [interrupted]" if m.interrupted else "",
        )

    def summary(self) -> str:
        lines = ["", "=" * 64, "SESSION SUMMARY", "=" * 64]
        stage_values: dict[str, list[float]] = {}
        for t in self.turns:
            for k, v in t.stages().items():
                stage_values.setdefault(k, []).append(v * 1e3)
        if stage_values:
            lines.append(f"{'stage':<14}{'p50 ms':>10}{'p95 ms':>10}{'n':>6}")
            for k, vals in stage_values.items():
                lines.append(f"{k:<14}{_pct(vals, 50):>10.0f}{_pct(vals, 95):>10.0f}{len(vals):>6}")
        lines.append("-" * 64)
        lines.append(f"interruptions          {self.interruptions}")
        if self.interruption_delays:
            d = [x * 1e3 for x in self.interruption_delays]
            lines.append(f"  detect delay p50     {_pct(d, 50):.0f} ms")
        lines.append(f"backchannels ignored   {self.backchannels_ignored}")
        lines.append(f"false interruptions    {self.false_interruptions} (agent resumed)")
        lines.append("=" * 64)
        return "\n".join(lines)


def _pct(values: list[float], p: int) -> float:
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[p - 1]
