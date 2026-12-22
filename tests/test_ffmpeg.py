import os
import shutil

import pytest

from omlx_audio_proxy.ffmpeg import (
    encode_pcm,
    encode_pcm_stream,
    resolve_ffmpeg,
    transcode_wav_to_pcm,
)
from omlx_audio_proxy.wavutil import wav_header

FFMPEG = shutil.which("ffmpeg") or ("/opt/homebrew/bin/ffmpeg" if os.path.isfile("/opt/homebrew/bin/ffmpeg") else None)
pytestmark = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg not installed")


def _pcm(duration_s=0.5, rate=24000):
    import math
    import struct

    n = int(duration_s * rate)
    return b"".join(
        struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * i / rate))) for i in range(n)
    )


def test_resolve_ffmpeg():
    assert resolve_ffmpeg(FFMPEG)


def test_encode_all_formats():
    pcm = _pcm()
    assert encode_pcm(pcm, "pcm", 24000, 1, FFMPEG) == pcm
    wav = encode_pcm(pcm, "wav", 24000, 1, FFMPEG)
    assert wav[:4] == b"RIFF"
    assert transcode_wav_to_pcm(wav, 24000, FFMPEG)[: len(pcm)] == pcm
    mp3 = encode_pcm(pcm, "mp3", 24000, 1, FFMPEG)
    assert len(mp3) > 100
    opus = encode_pcm(pcm, "opus", 24000, 1, FFMPEG)
    assert opus[:4] == b"OggS"
    flac = encode_pcm(pcm, "flac", 24000, 1, FFMPEG)
    assert flac[:4] == b"fLaC"


def test_stream_encode_mp3():
    import asyncio

    pcm = _pcm()

    async def gen():
        for i in range(0, len(pcm), 4096):
            yield pcm[i : i + 4096]

    async def run():
        return b"".join([c async for c in encode_pcm_stream(gen(), "mp3", 24000, 1, FFMPEG)])

    out = asyncio.run(run())
    assert len(out) > 100
