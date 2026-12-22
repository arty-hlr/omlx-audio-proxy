"""FFmpeg helpers: decode upstream WAVs to canonical PCM and encode output formats."""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
from typing import AsyncIterator, Sequence

OUTPUT_FORMATS = ("wav", "pcm", "mp3", "opus", "flac")


class FFmpegError(RuntimeError):
    pass


def resolve_ffmpeg(path: str) -> str:
    found = shutil.which(path)
    if found:
        return found
    if os.path.isfile(path) and os.access(path, os.X_OK):
        return path
    raise FFmpegError(f"ffmpeg executable not found: {path}")


def _output_args(fmt: str) -> Sequence[str]:
    if fmt == "mp3":
        return ("-c:a", "libmp3lame", "-q:a", "2", "-f", "mp3")
    if fmt == "opus":
        return ("-c:a", "libopus", "-b:a", "48k", "-application", "voip", "-f", "ogg")
    if fmt == "flac":
        return ("-c:a", "flac", "-f", "flac")
    if fmt == "wav":
        return ("-c:a", "pcm_s16le", "-f", "wav")
    raise ValueError(f"unsupported output format: {fmt}")


def transcode_wav_to_pcm(wav_bytes: bytes, sample_rate: int, ffmpeg: str) -> bytes:
    """Decode arbitrary WAV bytes to mono s16le PCM at the canonical rate."""
    exe = resolve_ffmpeg(ffmpeg)
    cmd = [exe, "-hide_banner", "-loglevel", "error", "-f", "wav", "-i", "pipe:0",
           "-f", "s16le", "-ac", "1", "-ar", str(sample_rate), "pipe:1"]
    proc = subprocess.run(cmd, input=wav_bytes, capture_output=True, timeout=300)
    if proc.returncode != 0:
        raise FFmpegError(proc.stderr.decode("utf-8", "replace")[-1000:])
    return proc.stdout


def transcode_to_wav_pcm16(audio_bytes: bytes, sample_rate: int, ffmpeg: str) -> bytes:
    """Decode any ffmpeg-readable audio upload to monaural 16-bit PCM WAV (for STT upstreams)."""
    exe = resolve_ffmpeg(ffmpeg)
    cmd = [exe, "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
           "-c:a", "pcm_s16le", "-ac", "1", "-ar", str(sample_rate), "-f", "wav", "pipe:1"]
    proc = subprocess.run(cmd, input=audio_bytes, capture_output=True, timeout=300)
    if proc.returncode != 0:
        raise FFmpegError(proc.stderr.decode("utf-8", "replace")[-1000:])
    return proc.stdout


def encode_pcm(pcm: bytes, fmt: str, sample_rate: int, channels: int, ffmpeg: str) -> bytes:
    """One-shot encode of canonical PCM to the requested output format."""
    if fmt == "pcm":
        return pcm
    if fmt == "wav":
        from .wavutil import wav_header

        return wav_header(sample_rate, channels, 16, len(pcm)) + pcm
    exe = resolve_ffmpeg(ffmpeg)
    cmd = [exe, "-hide_banner", "-loglevel", "error", "-f", "s16le", "-ar", str(sample_rate),
           "-ac", str(channels), "-i", "pipe:0", *_output_args(fmt), "pipe:1"]
    proc = subprocess.run(cmd, input=pcm, capture_output=True, timeout=300)
    if proc.returncode != 0:
        raise FFmpegError(proc.stderr.decode("utf-8", "replace")[-1000:])
    return proc.stdout


async def encode_pcm_stream(
    pcm_chunks: AsyncIterator[bytes],
    fmt: str,
    sample_rate: int,
    channels: int,
    ffmpeg: str,
) -> AsyncIterator[bytes]:
    """Stream-encode canonical PCM chunks through ffmpeg (mp3/opus/flac)."""
    exe = resolve_ffmpeg(ffmpeg)
    cmd = [exe, "-hide_banner", "-loglevel", "error", "-f", "s16le", "-ar", str(sample_rate),
           "-ac", str(channels), "-i", "pipe:0", *_output_args(fmt), "pipe:1"]
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

    async def _feed() -> None:
        try:
            async for chunk in pcm_chunks:
                proc.stdin.write(chunk)
                await proc.stdin.drain()
        except Exception:
            proc.kill()
            raise
        finally:
            try:
                proc.stdin.close()
            except Exception:
                pass

    feeder = asyncio.create_task(_feed())
    stderr_task = asyncio.create_task(proc.stderr.read())
    try:
        while True:
            chunk = await proc.stdout.read(65536)
            if not chunk:
                break
            yield chunk
    finally:
        try:
            await feeder
        except Exception:
            pass
        try:
            err = await asyncio.wait_for(stderr_task, timeout=5)
        except Exception:
            err = b""
        rc = await proc.wait()
        if rc != 0 and err:
            raise FFmpegError(err.decode("utf-8", "replace")[-1000:])
