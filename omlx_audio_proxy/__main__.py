"""Entrypoint: python -m omlx_audio_proxy [--host] [--port] [--voices] [--backend-url]."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="oMLX audio proxy (OpenAI-compatible TTS/STT)")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--voices", default=None, help="path to voices.yaml")
    parser.add_argument("--backend-url", default=None, help="oMLX base URL, e.g. http://127.0.0.1:8001/v1")
    parser.add_argument("--log-level", default=None)
    args = parser.parse_args()
    if args.host:
        os.environ["HOST"] = args.host
    if args.port:
        os.environ["PORT"] = str(args.port)
    if args.voices:
        os.environ["VOICES_FILE"] = str(Path(args.voices).expanduser())
    if args.backend_url:
        os.environ["OMLX_BASE_URL"] = args.backend_url
    if args.log_level:
        os.environ["LOG_LEVEL"] = args.log_level
    from .config import Settings

    settings = Settings.from_env()
    uvicorn.run("omlx_audio_proxy.app:app", host=settings.host, port=settings.port,
                log_level=settings.log_level)


if __name__ == "__main__":
    main()
