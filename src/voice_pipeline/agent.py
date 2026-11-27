"""The orchestrator. One loop reads 32 ms microphone chunks and drives everything.

  chunk ──► Silero VAD ──────────► user turn state machine ──► Moonshine STT
        └─► backchannel detector ─► interruption decisions (while the agent talks)

User turn: idle ─speech─► speaking ─silence─► ask Smart Turn at 0.25 / 0.5 / 0.8 s
           done (or 1.2 s of silence) ─► final transcript ─► reply

Reply: a Response thread streams LLM tokens ─► speakable chunks ─► Kokoro ─► speaker queue

Interruption while the agent is audible:
  p(floor) high for 60 ms, or 1.2 s of overlap ─► pause speaker, start a user turn
     then real words      ─► cancel the reply, history keeps only what was heard
     then nothing/filler  ─► false interruption, resume where it paused
  backchannel ("mm hmm")  ─► keep talking
"""

from __future__ import annotations

import collections
import logging
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from .audio import MIC_BLOCK, MIC_RATE, Microphone, Speaker
from .config import Settings
from .detectors import BackchannelDetector, Frame, SileroVAD, SmartTurn
from .llm import GroqLLM, clean_for_speech, speakable_chunks
from .metrics import SessionMetrics, TurnMetrics
from .speech import KokoroTTS, StreamingSTT, ends_sentence, is_backchannel

log = logging.getLogger(__name__)

CHUNK_S = MIC_BLOCK / MIC_RATE
YOU = "\033[33mYOU:\033[0m"
AGENT = "\033[36mAGENT:\033[0m"


@dataclass
class Response:
    """One agent reply, generated on its own thread."""

    metrics: TurnMetrics
    cancel: threading.Event = field(default_factory=threading.Event)
    segments: list[tuple[int, str]] = field(default_factory=list)  # (speaker segment id, text)
    done: bool = False

    def heard_text(self, speaker: Speaker) -> str:
        return " ".join(text for seg_id, text in self.segments if seg_id in speaker.started_at)

    def first_playback(self, speaker: Speaker) -> float:
        return speaker.started_at.get(self.segments[0][0], 0.0) if self.segments else 0.0


class VoiceAgent:
    def __init__(self, settings: Settings):
        self.cfg = settings
        log.info("loading Silero VAD, Smart Turn and backchannel detector")
        self.vad = SileroVAD(settings.silero_path)
        self.turn = SmartTurn(settings.smart_turn_path)
        self.backchannel = BackchannelDetector(settings.backchannel_dir)
        log.info("loading Moonshine STT")
        self.stt = StreamingSTT(settings.moonshine_dir)
        log.info("loading Kokoro TTS")
        self.tts = KokoroTTS(settings.kokoro_model, settings.kokoro_voices, settings.tts_voice, settings.tts_speed)
        self.llm = GroqLLM(settings.groq_api_key, settings.llm_model, settings.llm_temperature, settings.llm_max_tokens)
        self.mic = Microphone(settings.input_device)
        self.speaker = Speaker(settings.output_device)
        self.metrics = SessionMetrics()
        self.history: list[dict] = []

        # User turn state
        self._preroll: collections.deque[np.ndarray] = collections.deque(maxlen=int(settings.preroll_s / CHUNK_S))
        self._in_turn = False
        self._turn_audio: list[np.ndarray] = []
        self._voiced_run = 0
        self._last_voice_t = 0.0
        self._eot_checks_done = 0
        self._eot_prob = 0.0
        self._carry_text = ""

        # Agent and interruption state
        self._response: Response | None = None
        self._paused_for: Response | None = None
        self._overlap_start: float | None = None
        self._floor_run = 0
        self._ignore_mic_until = 0.0

        self._warm_up()

    def _warm_up(self) -> None:
        """The first ONNX run is about 10x slower; pay that cost before the user talks."""
        t = time.perf_counter()
        self.turn.predict(np.zeros(MIC_RATE, np.float32))
        self.tts.synthesize("Hi.")
        log.info("models warm in %.1fs", time.perf_counter() - t)

    def run(self) -> None:
        self.mic.start()
        self.speaker.start()
        log.info(
            "LLM %s | voice %s | barge in %s",
            self.cfg.llm_model,
            self.cfg.tts_voice,
            "on" if self.cfg.barge_in else "off",
        )
        if self.cfg.barge_in:
            log.warning("barge in is on: use headphones, or the agent will hear itself")
        log.info("\033[32mREADY, start talking (Ctrl+C to quit)\033[0m")
        try:
            while True:
                chunk, t = self.mic.read()
                self._on_chunk(chunk, t)
        finally:
            print(self.metrics.summary())

    # Main loop step

    def _on_chunk(self, chunk: np.ndarray, t: float) -> None:
        frames = self.backchannel.push(chunk, t, self.speaker.bot_state)
        p_voice = self.vad(chunk)
        self._reap_response()

        if self._agent_audible():
            if not self.cfg.barge_in:
                return
            if self._detect_interruption(frames, p_voice, t):
                self._start_user_turn(t)
                return
            self._preroll.append(chunk)
            return

        if t >= self._ignore_mic_until:
            self._track_user_turn(chunk, p_voice, t)

    # Interruption

    def _agent_audible(self) -> bool:
        return self._response is not None and self._paused_for is None and (self.speaker.busy or self.speaker.speaking)

    def _detect_interruption(self, frames: list[Frame], p_voice: float, t: float) -> bool:
        if p_voice >= self.cfg.vad_on and self._overlap_start is None:
            self._overlap_start = t
        if p_voice < self.cfg.vad_off:
            if self._overlap_start is not None and t - self._overlap_start >= self.cfg.min_speech_s:
                self.metrics.backchannels_ignored += 1
                log.info("backchannel, kept talking")
            self._overlap_start = None
            self._floor_run = 0
            return False
        if self._overlap_start is None:
            return False

        for f in frames:
            self._floor_run = self._floor_run + 1 if f.p_floor >= self.cfg.floor_threshold else 0
        overlap = t - self._overlap_start
        by_model = self._floor_run >= 3 and overlap >= self.cfg.min_interrupt_s
        if not (by_model or overlap >= self.cfg.backstop_interrupt_s):
            return False

        self.metrics.interruptions += 1
        self.metrics.interruption_delays.append(overlap)
        log.info(
            "INTERRUPTED by user (%s, %.0f ms after they started)", "model" if by_model else "backstop", overlap * 1e3
        )
        self.speaker.pause()
        self._paused_for = self._response
        self._overlap_start = None
        self._floor_run = 0
        return True

    def _resume_after_false_interruption(self) -> None:
        log.info("false interruption, resuming")
        self.metrics.false_interruptions += 1
        self.stt.cancel()
        self._in_turn = False
        self._paused_for = None
        self.speaker.resume()

    # User turn

    def _start_user_turn(self, t: float) -> None:
        self._in_turn = True
        self._eot_checks_done = 0
        self._last_voice_t = t
        self._turn_audio = list(self._preroll)
        self.stt.begin()
        for c in self._turn_audio:
            self.stt.feed(c)
        # The user kept talking before the reply made a sound: drop the reply and
        # merge what they said before with what they are saying now.
        r = self._response
        if r is not None and self._paused_for is None and not r.segments:
            r.cancel.set()
            self._response = None
            if self.history and self.history[-1]["role"] == "user":
                self._carry_text = self.history.pop()["content"]

    def _track_user_turn(self, chunk: np.ndarray, p_voice: float, t: float) -> None:
        if not self._in_turn:
            self._preroll.append(chunk)
            self._voiced_run = self._voiced_run + 1 if p_voice >= self.cfg.vad_on else 0
            if self._voiced_run * CHUNK_S >= self.cfg.min_speech_s:
                self._start_user_turn(t)
                log.info("... hearing you")
            elif self._paused_for is not None and t - self._paused_since() > self.cfg.false_interruption_timeout_s:
                self._resume_after_false_interruption()
            return

        self._turn_audio.append(chunk)
        self.stt.feed(chunk)
        if p_voice >= self.cfg.vad_off:
            self._last_voice_t = t
            self._eot_checks_done = 0
            return

        silence = t - self._last_voice_t
        checks = self.cfg.eot_check_silences_s
        if self._eot_checks_done < len(checks) and silence >= checks[self._eot_checks_done]:
            self._eot_checks_done += 1
            if self._turn_complete(silence):
                self._finish_user_turn(t)
                return
        if silence >= self.cfg.eot_max_silence_s:
            self._finish_user_turn(t)

    def _turn_complete(self, silence: float) -> bool:
        """Fuse Smart Turn (audio) with the live transcript's punctuation (text)."""
        self._eot_prob = self.turn.predict(np.concatenate(self._turn_audio))
        partial = self.stt.partial_text
        if self._eot_prob >= self.cfg.eot_threshold:
            return True
        if silence >= 0.5 and self._eot_prob >= 0.1 and ends_sentence(partial):
            log.debug("turn complete by punctuation (p=%.2f, %r)", self._eot_prob, partial[-40:])
            return True
        log.debug("not done yet (p=%.2f, %r)", self._eot_prob, partial[-40:])
        return False

    def _paused_since(self) -> float:
        return self.speaker.stopped_at or time.monotonic()

    def _finish_user_turn(self, t: float) -> None:
        self._in_turn = False
        self._voiced_run = 0
        self._preroll.clear()
        m = TurnMetrics(user_stopped=self._last_voice_t, eot_decided=t, eot_prob=self._eot_prob)
        try:
            text = self.stt.finish().result(timeout=10)
        except Exception:
            log.exception("STT failed")
            text = ""
        m.stt_done = time.monotonic()

        if is_backchannel(text):
            if self._paused_for is not None:
                self._resume_after_false_interruption()
                return
            if not self._carry_text:
                if text:
                    log.info("ignored filler %r", text)
                return
            text = ""
        if self._carry_text:
            text = f"{self._carry_text} {text}".strip()
            self._carry_text = ""

        log.info("%s %s", YOU, text)
        if self._paused_for is not None:
            self._commit_interrupted(self._paused_for)
            self._paused_for = None
        self._respond(text, m)

    # Agent turn

    def _respond(self, text: str, m: TurnMetrics) -> None:
        self.history.append({"role": "user", "content": text})
        self._response = Response(metrics=m)
        self.speaker.begin_turn()
        threading.Thread(target=self._generate, args=(self._response,), name="response", daemon=True).start()

    def _generate(self, r: Response) -> None:
        messages = [{"role": "system", "content": self.cfg.system_prompt}]
        messages += self.history[-self.cfg.max_history_messages :]

        def tokens():
            for tok in self.llm.stream(messages, r.cancel):
                r.metrics.llm_first_token = r.metrics.llm_first_token or time.monotonic()
                yield tok

        try:
            for chunk in speakable_chunks(tokens()):
                if r.cancel.is_set():
                    break
                r.metrics.first_sentence = r.metrics.first_sentence or time.monotonic()
                speech = clean_for_speech(chunk)
                if not speech:
                    continue
                audio = self.tts.synthesize(speech)
                if r.cancel.is_set():
                    break
                r.metrics.first_audio = r.metrics.first_audio or time.monotonic()
                r.segments.append((self.speaker.enqueue(audio), chunk))
                log.info("%s %s", AGENT, chunk)
        except Exception:
            log.exception("reply failed")
        finally:
            r.done = True

    def _reap_response(self) -> None:
        """Finalise a reply once it has fully played."""
        r = self._response
        if r is None or not r.done or self.speaker.busy or self._paused_for is r:
            return
        self._response = None
        if r.cancel.is_set():
            return
        if r.segments:
            r.metrics.playback_start = r.first_playback(self.speaker)
            self.history.append({"role": "assistant", "content": " ".join(t for _, t in r.segments)})
        self.metrics.record_turn(r.metrics)
        if not self.cfg.barge_in:
            self._ignore_mic_until = time.monotonic() + self.cfg.echo_tail_s
            self.mic.drain()

    def _commit_interrupted(self, r: Response) -> None:
        """A confirmed interruption: stop everything and keep only what was heard."""
        r.cancel.set()
        self.speaker.clear()
        heard = r.heard_text(self.speaker)
        if heard:
            self.history.append({"role": "assistant", "content": f"{heard} [interrupted by user]"})
        r.metrics.playback_start = r.first_playback(self.speaker)
        r.metrics.interrupted = True
        self.metrics.record_turn(r.metrics)
        if self._response is r:
            self._response = None
