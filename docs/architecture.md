# Architecture

A real-time voice agent built from scratch: no voice framework. Everything except
the LLM runs locally on CPU, and all models are open source.

```
                       ┌──────────────────────── main loop: one 32 ms mic chunk at a time ──────────────────────┐
                       │                                                                                         │
  Mic 16 kHz ──► chunk ┼──► Silero VAD ──► P(speech) ──► USER-TURN STATE MACHINE                                 │
                       │                                   idle ─speech─► speaking ─silence 250 ms─► Smart Turn │
                       │                                     ▲                 ▲                      │          │
                       │                                     │                 └─── not done ◄────────┤          │
                       │                                     │                                        ▼ done     │
                       │                                     │         Moonshine STT (streaming, fed live)       │
                       │                                     │                       │ final text                │
                       │                                     │                       ▼                           │
                       │                                     │   RESPONSE THREAD: Groq LLM ─tokens─► sentences   │
                       │                                     │                                ─► Kokoro TTS      │
                       │                                     │                                ─► speaker queue   │
                       │                                     │                                                   │
                       └──► Backchannel detector ──► p(floor) / p(backchannel) (only acted on while agent talks)  │
                                    ▲  bot_state (is agent speaking? for how long?)                              │
                                    └──────────────────── Speaker (24 kHz, pause / resume / clear) ◄─────────────┘
```

## Components

| Stage | Model | License | Size | Why |
|---|---|---|---|---|
| VAD | Silero VAD v5 | MIT | 2 MB | ~0.25 ms per 32 ms frame, robust to noise |
| End of turn | Pipecat Smart Turn v3.2 | BSD-2 | 8 MB | Audio model: hears intonation, not just silence |
| Interruption | Pipecat backchannel detector | BSD-2 | 4 MB | Audio model: "mm-hmm" vs "wait, stop" in ~150-300 ms |
| STT | Moonshine Medium Streaming | MIT | 245 M params | Streaming, WER 6.65 % (Open ASR avg) |
| LLM | Groq `openai/gpt-oss-120b` | API | – | Fast hosted inference (only cloud piece) |
| TTS | Kokoro-82M int8 (kokoro-onnx) | Apache-2.0 | 92 MB | Best quality/size open TTS |

## How a turn ends (endpointing)

1. VAD hysteresis: speech starts at P ≥ 0.5, continues while P ≥ 0.35.
2. After 250 ms of silence, Smart Turn scores the whole turn audio (last 8 s).
3. P(done) ≥ 0.5: end turn now. Otherwise keep listening.
4. Safety net: 1.6 s of silence ends the turn regardless.

Silence-only endpointing must wait about 700 ms or more to avoid cutting people off. The model
lets us answer after about 250 ms when the sentence is clearly finished, and wait longer
when it isn't ("my number is ... uh ...").

## How interruption works

While the agent is audible, every 40 ms of mic audio goes to the backchannel detector
together with `bot_state` (agent speaking? seconds since it started, since its last
pause, since it stopped).

| Situation | Decision | Action |
|---|---|---|
| p(floor) ≥ 0.7 for 3 frames (60 ms) and ≥ 150 ms of overlap | real interruption | pause speaker, start user turn |
| overlap ≥ 1.2 s, model unsure | backstop | same |
| speech ends and floor never won | backchannel | keep talking |
| paused, then transcript is empty / "yeah" / "okay" | false interruption | resume where it paused |
| paused, then real words | confirmed | cancel LLM + TTS, keep only what was heard in history |

The speaker *pauses* rather than *clears*, so a cough doesn't lose the rest of the reply.
History stores only the sentences that actually started playing, plus
"[interrupted by user]", so the LLM knows what the user heard.

## Latency

Every turn logs:

```
end-of-turn 250ms (p=0.97) | stt 280ms | llm ttft 450ms | tts ttfb 1000ms | E2E 2000ms
```

| Metric | Meaning |
|---|---|
| end_of_turn | user stopped speaking → we decided the turn ended |
| stt_final | turn ended → final transcript ready |
| llm_ttft | transcript → first LLM token |
| tts_ttfb | first sentence ready → its audio synthesized |
| e2e | user stopped speaking → agent audio starts (what users feel) |

Ctrl+C prints p50/p95 for each stage, plus interruption counts and detection delay.

## Latency levers (where the time goes)

* **TTS is the bottleneck on CPU.** Kokoro needs about 0.45 s of compute per second of audio,
  plus about 0.4 s of overhead per call. The first chunk is cut at the first comma to start sooner.
* LLM and TTS are pipelined: sentence N+1 is synthesized while sentence N plays.
* STT is streamed during speech, so only the tail is decoded at end of turn.
* Models are warmed up at start (the first ONNX run is about 10× slower).

## Known limitations

* **No echo cancellation.** With laptop speakers the agent hears itself. Use headphones,
  or run with `--no-barge-in`.
* Smart Turn and the backchannel model are trained on human speech. They misjudge
  synthetic (TTS) voices, so test them with a real voice.
* Interruption detector: English only.
