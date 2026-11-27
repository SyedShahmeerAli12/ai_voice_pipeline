"""Command line interface.

voiceagent run        talk to the agent (default)
voiceagent download   fetch all models into ./models
voiceagent devices    list microphones and speakers
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import os
import shutil
import sys
import urllib.request
import warnings
from pathlib import Path

from voice_pipeline.config import Settings

KOKORO_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
SILERO_URL = "https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx"


def _setup_console(debug: bool) -> None:
    os.system("")  # enable ANSI colours on Windows terminals
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    warnings.filterwarnings("ignore")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    logging.basicConfig(
        level=logging.DEBUG if debug else logging.INFO,
        format="%(asctime)s.%(msecs)03d %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ("httpx", "phonemizer", "httpcore", "groq"):
        logging.getLogger(noisy).setLevel(logging.ERROR)


def cmd_run(args: argparse.Namespace) -> None:
    settings = Settings()
    overrides = {
        k: v
        for k, v in {"input_device": args.input_device, "output_device": args.output_device}.items()
        if v is not None
    }
    if args.no_barge_in:
        overrides["barge_in"] = False
    settings = dataclasses.replace(settings, **overrides)
    settings.validate()

    print("Loading models (the first run can take up to a minute)...", flush=True)
    from voice_pipeline.agent import VoiceAgent

    try:
        VoiceAgent(settings).run()
    except KeyboardInterrupt:
        pass


def cmd_download(_: argparse.Namespace) -> None:
    from huggingface_hub import hf_hub_download
    from moonshine_voice import ModelArch, get_model_for_language

    s = Settings()

    def fetch(url: str, dest: Path) -> None:
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            print("downloading", dest.name, flush=True)
            urllib.request.urlretrieve(url, dest)

    fetch(SILERO_URL, s.silero_path)
    hf_hub_download("pipecat-ai/smart-turn-v3", s.smart_turn_path.name, local_dir=s.smart_turn_path.parent)
    for name in ("backchannel-fp32.onnx", "model.json"):
        hf_hub_download("pipecat-ai/backchannel-detector", name, local_dir=s.backchannel_dir)
    fetch(KOKORO_URL + s.kokoro_model.name, s.kokoro_model)
    fetch(KOKORO_URL + s.kokoro_voices.name, s.kokoro_voices)
    get_model_for_language("en", ModelArch.MEDIUM_STREAMING, cache_root=s.moonshine_dir)
    for cache in s.models_dir.glob("*/.cache"):
        shutil.rmtree(cache, ignore_errors=True)
    print(f"All models ready in {s.models_dir}")


def cmd_devices(_: argparse.Namespace) -> None:
    from voice_pipeline.audio import list_devices

    print(list_devices())
    print("\n> default input, < default output. Set INPUT_DEVICE / OUTPUT_DEVICE in .env")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="voiceagent", description="Local real time voice agent")
    sub = parser.add_subparsers(dest="command")

    run = sub.add_parser("run", help="talk to the agent")
    run.add_argument("--input-device", type=int)
    run.add_argument("--output-device", type=int)
    run.add_argument("--no-barge-in", action="store_true", help="disable interruptions (no headphones)")
    run.add_argument("--debug", action="store_true", help="show end of turn decisions")
    run.set_defaults(func=cmd_run)
    sub.add_parser("download", help="download all models").set_defaults(func=cmd_download)
    sub.add_parser("devices", help="list audio devices").set_defaults(func=cmd_devices)

    args = parser.parse_args(argv)
    if args.command is None:
        args = parser.parse_args(["run", *(argv or [])])
    _setup_console(getattr(args, "debug", False))
    args.func(args)


if __name__ == "__main__":
    main()
