# AI Voice Pipeline

A real time voice assistant built from scratch with open source models. Every speech model runs on your own machine, on the CPU, with no GPU and no PyTorch. The only cloud call is the language model, served by Groq on its free tier.

You talk, it listens, it knows when you have finished, it answers out loud, and you can interrupt it in the middle of a sentence like you would a person.

## Features

* Voice activity detection with Silero VAD
* Streaming speech to text with Moonshine, transcribing while you talk
* Audio based end of turn detection with Smart Turn v3.2, so a thinking pause is not mistaken for the end of a sentence
* Streaming replies from GPT OSS 120B on Groq
* Natural speech with Kokoro 82M, pipelined sentence by sentence
* Audio based interruption handling with the Pipecat backchannel detector: "wait, stop" interrupts, "mm hmm" does not
* False interruption recovery: a cough pauses the agent and it resumes where it stopped
* Chat history that keeps only what the user actually heard
* Per turn latency metrics with a p50 and p95 session report

## Architecture

**Hear:** Microphone (16 kHz, 32 ms chunks) → Silero VAD → turn state machine → Moonshine STT, streamed while you talk

**Decide:** silence → Smart Turn scores the last 8 seconds of audio, fused with the live transcript's punctuation → final transcript

**Think:** transcript and chat history → Groq LLM, streamed

**Speak:** tokens → speakable chunks → Kokoro TTS → speaker queue → headphones

**Interrupt:** microphone and agent speaking state → backchannel detector every 40 ms → pause, resume or clear the speaker queue and cancel the reply

<table>
<tr><th>Thread</th><th>Responsibility</th></tr>
<tr><td>Audio input callback</td><td>Captures microphone chunks into a queue</td></tr>
<tr><td>Main loop</td><td>VAD, backchannel detector, turn state machine, Smart Turn, interruption decisions</td></tr>
<tr><td>STT worker</td><td>Moonshine transcription, never blocks the main loop</td></tr>
<tr><td>Response thread</td><td>LLM stream, chunking, Kokoro synthesis</td></tr>
<tr><td>Audio output callback</td><td>Plays the speaker queue in 20 ms blocks and records what was heard</td></tr>
</table>

Open `docs/pipeline.html` in a browser for an interactive diagram where you can click every component and step through a full turn or an interruption. `docs/architecture.md` explains the design decisions.

## Models

<table>
<tr><th>Stage</th><th>Model</th><th>License</th><th>Size</th><th>Runs on</th></tr>
<tr><td>Voice activity</td><td>Silero VAD v5</td><td>MIT</td><td>2 MB</td><td>CPU</td></tr>
<tr><td>End of turn</td><td>Pipecat Smart Turn v3.2</td><td>BSD 2 Clause</td><td>8.7 MB</td><td>CPU</td></tr>
<tr><td>Interruption</td><td>Pipecat backchannel detector</td><td>BSD 2 Clause</td><td>3.9 MB</td><td>CPU</td></tr>
<tr><td>Speech to text</td><td>Moonshine Medium Streaming</td><td>MIT</td><td>259 MB</td><td>CPU</td></tr>
<tr><td>Text to speech</td><td>Kokoro 82M int8</td><td>Apache 2.0</td><td>120 MB</td><td>CPU</td></tr>
<tr><td>Language model</td><td>GPT OSS 120B</td><td>Apache 2.0</td><td>hosted</td><td>Groq API</td></tr>
</table>

## Measured latency

From a live conversation on a 4 core laptop CPU (Intel i7 10610U). End to end is the time from when you stop talking to the first word of the answer.

<table>
<tr><th>Stage</th><th>Time</th></tr>
<tr><td>End of turn decision</td><td>250 ms</td></tr>
<tr><td>Final transcript</td><td>150 to 300 ms</td></tr>
<tr><td>LLM first token</td><td>400 to 500 ms</td></tr>
<tr><td>TTS first audio</td><td>700 to 1200 ms</td></tr>
<tr><td><b>End to end</b></td><td><b>about 1.8 s</b></td></tr>
<tr><td>Interruption detected</td><td>156 to 188 ms after the user starts talking</td></tr>
</table>

## Installation

Requirements: Python 3.10 or newer and a free Groq API key from https://console.groq.com/keys

Inside a fresh virtual environment:

```
git clone https://github.com/SyedShahmeerAli12/ai_voice_pipeline.git
cd ai_voice_pipeline
pip install .
voiceagent download
```

`voiceagent download` fetches every model into `./models` (about 390 MB).

Copy `.env.example` to `.env` and paste your key after `GROQ_API_KEY=`

## Usage

```
voiceagent
```

Wait for `READY`, then talk. Press Ctrl+C to stop and print the latency report.

```
voiceagent devices
```

lists microphones and speakers. Put the numbers you want in `.env` as `INPUT_DEVICE` and `OUTPUT_DEVICE`.

**Use headphones.** There is no echo cancellation yet, so through laptop speakers the agent hears itself and interrupts itself. Without headphones set `BARGE_IN=0` in `.env`.

If Windows Smart App Control blocks the `voiceagent` launcher, run the package folder directly: `python src/voice_pipeline`

## Configuration

All settings are read from `.env`:

<table>
<tr><th>Variable</th><th>Purpose</th><th>Default</th></tr>
<tr><td>GROQ_API_KEY</td><td>Groq API key</td><td>required</td></tr>
<tr><td>LLM_MODEL</td><td>Any model id from your Groq console</td><td>GPT OSS 120B</td></tr>
<tr><td>TTS_VOICE</td><td>Kokoro voice such as af_heart, am_michael, bf_emma</td><td>af_heart</td></tr>
<tr><td>TTS_SPEED</td><td>Speaking speed</td><td>1.0</td></tr>
<tr><td>BARGE_IN</td><td>1 allows interrupting the agent, 0 disables it</td><td>1</td></tr>
<tr><td>EOT_THRESHOLD</td><td>Confidence Smart Turn needs before replying. Raise it if the agent cuts you off</td><td>0.5</td></tr>
<tr><td>EOT_MAX_SILENCE</td><td>Seconds of silence that always end a turn</td><td>1.2</td></tr>
<tr><td>FLOOR_THRESHOLD</td><td>Confidence the interruption model needs before the agent stops</td><td>0.7</td></tr>
<tr><td>INPUT_DEVICE, OUTPUT_DEVICE</td><td>Audio device numbers</td><td>system default</td></tr>
<tr><td>MODELS_DIR</td><td>Where models are stored</td><td>./models</td></tr>
</table>

## Testing

```
pip install .[dev]
pytest
```

<table>
<tr><th>Suite</th><th>What it checks</th><th>Needs</th></tr>
<tr><td>tests/test_text.py</td><td>Sentence chunking, transcript cleanup, backchannel words</td><td>nothing</td></tr>
<tr><td>tests/test_models.py</td><td>Each model on synthetic speech: VAD, STT accuracy, Smart Turn, interruption versus backchannel</td><td>models</td></tr>
<tr><td>tests/test_e2e.py</td><td>A full conversation played into a fake microphone, including an interruption, with assertions on history, interruption delay and latency</td><td>models and API key</td></tr>
</table>

Suites skip themselves when their requirements are missing.

## Project structure

```
src/voice_pipeline/
  __main__.py    command line interface: run, download, devices
  agent.py       orchestrator: turn state machine, interruptions, reply pipeline
  detectors.py   Silero VAD, Smart Turn, backchannel detector (ONNX)
  speech.py      Moonshine streaming STT, Kokoro TTS, transcript cleanup
  llm.py         Groq streaming client, speakable chunking
  audio.py       microphone and the interruptible speaker queue
  metrics.py     per turn latency and session report
  config.py      settings from the environment
tests/           unit, model and end to end tests
docs/            architecture notes and interactive diagram
```

## How it works

The microphone delivers 32 ms chunks. Silero VAD marks speech, and every chunk of the user's turn streams into Moonshine so the transcript is nearly finished when they stop. After a short silence Smart Turn listens to the last 8 seconds of audio and decides whether the user has finished, supported by the punctuation in the live transcript. The text goes to Groq, the reply streams back and is cut into speakable chunks, and Kokoro voices each chunk while the previous one plays. While the agent talks, the backchannel detector checks the user's voice every 40 ms. A real interruption pauses the speaker within about 170 ms. Real words then cancel the reply, while silence or filler resumes it.

## License

MIT for this code. Each model keeps its own license, listed above.
