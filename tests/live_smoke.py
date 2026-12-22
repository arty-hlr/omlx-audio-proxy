"""Live smoke test against a real oMLX backend. Run on the service host:

    RUN_LIVE=1 python tests/live_smoke.py

Requires the repo voices.yaml to point at real ref audio and oMLX reachable (OMLX_API_KEY
or ~/.omlx/settings.json). Exercises buffered + streaming, mp3/pcm/wav, per-language
routing across two models, /voices, and STT pass-through.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from omlx_audio_proxy.app import create_app  # noqa: E402
from omlx_audio_proxy.config import Settings  # noqa: E402


async def main() -> int:
    if os.environ.get("RUN_LIVE") != "1":
        print("set RUN_LIVE=1 to run the live smoke test")
        return 2
    settings = Settings.from_env()
    app = create_app(settings)
    transport = httpx.ASGITransport(app=app)
    ok = True

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal ok
        print(("PASS" if cond else "FAIL"), name, detail)
        ok = ok and cond

    async with httpx.AsyncClient(transport=transport, base_url="http://proxy", timeout=600) as client:
        r = await client.get("/v1/audio/voices")
        check("voices", r.status_code == 200 and "sky" in r.json().get("voices", []), r.text[:200])

        text = "The Fowl Manor operation begins at midnight."
        r = await client.post("/v1/audio/speech", json={"input": text, "voice": "sky", "response_format": "wav"})
        check("tts wav", r.status_code == 200 and r.content[:4] == b"RIFF", f"{r.status_code} {len(r.content)}b")
        wav_bytes = r.content

        r = await client.post("/v1/audio/speech", json={"input": text, "voice": "sky", "response_format": "mp3"})
        check("tts mp3", r.status_code == 200 and r.headers["content-type"] == "audio/mpeg", f"{r.status_code} {len(r.content)}b")
        mp3_bytes = r.content

        r = await client.post("/v1/audio/speech", json={"input": text, "voice": "sky", "response_format": "pcm"})
        check("tts pcm", r.status_code == 200 and r.headers.get("x-audio-sample-rate") == "24000"
              and len(r.content) > 1000, f"{r.status_code} {len(r.content)}b")

        # streaming pcm
        chunks = []
        async with client.stream("POST", "/v1/audio/speech", json={
            "input": text, "voice": "sky", "response_format": "pcm", "stream": True,
        }) as s:
            status = s.status_code
            hdr = s.headers.get("x-audio-sample-rate")
            async for b in s.aiter_bytes():
                chunks.append(b)
        streamed = b"".join(chunks)
        check("tts stream pcm", status == 200 and hdr == "24000" and len(streamed) > 1000,
              f"{status} {len(streamed)}b")

        # streaming mp3
        chunks = []
        async with client.stream("POST", "/v1/audio/speech", json={
            "input": text, "voice": "sky", "response_format": "mp3", "stream": True,
        }) as s:
            status = s.status_code
            async for b in s.aiter_bytes():
                chunks.append(b)
        smp3 = b"".join(chunks)
        check("tts stream mp3", status == 200 and len(smp3) > 100, f"{status} {len(smp3)}b")

        # mixed-language routing: en (OmniVoice clone) + fr (Voxtral preset)
        mixed = "Hello, how are you today? Bonjour, comment allez-vous aujourd'hui ?"
        r = await client.post("/v1/audio/speech", json={"input": mixed, "voice": "sky", "response_format": "pcm"})
        check("mixed language pcm", r.status_code == 200 and len(r.content) > 24000, f"{r.status_code} {len(r.content)}b")
        mixed_pcm = r.content

        # STT of the generated mp3 (tests conversion path + default model from voices.yaml)
        r = await client.post("/v1/audio/transcriptions",
                              files={"file": ("speech.mp3", mp3_bytes, "audio/mpeg")})
        body = r.text
        check("stt mp3", r.status_code == 200 and "midnight" in body.lower() and "operation" in body.lower(),
              f"{r.status_code} {body[:200]}")

        # STT of the mixed-language pcm wrapped as wav
        from omlx_audio_proxy.wavutil import wav_header
        mixed_wav = wav_header(24000, 1, 16, len(mixed_pcm)) + mixed_pcm
        r = await client.post("/v1/audio/transcriptions",
                              files={"file": ("mixed.wav", mixed_wav, "audio/wav")})
        body = r.text
        check("stt mixed", r.status_code == 200 and ("bonjour" in body.lower() or "hello" in body.lower()),
              f"{r.status_code} {body[:300]}")

    await app.state.backend.close()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
