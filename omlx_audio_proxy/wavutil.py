"""WAV header handling for streaming upstream TTS."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Optional


class WavFormatError(ValueError):
    pass


@dataclass
class WavFormat:
    channels: int
    sample_rate: int
    bits_per_sample: int

    @property
    def block_align(self) -> int:
        return self.channels * (self.bits_per_sample // 8)


class WavStreamParser:
    """Extract PCM payload from an upstream WAV byte stream, feeding arbitrary chunk sizes.

    Handles standard RIFF/WAVE streams whose header is followed directly by the 'data'
    chunk (what oMLX emits). Returns payload bytes once the header has been consumed.
    """

    def __init__(self) -> None:
        self._buf = bytearray()
        self._pos = 12
        self._fmt: Optional[WavFormat] = None
        self._header_done = False
        self.format: Optional[WavFormat] = None
        self._saw_riff = False

    def feed(self, data: bytes) -> bytes:
        if self._header_done:
            return data
        if not data:
            return b""
        self._buf.extend(data)
        if not self._saw_riff:
            if len(self._buf) < 12:
                return b""
            if bytes(self._buf[0:4]) != b"RIFF" or bytes(self._buf[8:12]) != b"WAVE":
                raise WavFormatError("upstream stream is not a RIFF/WAVE stream")
            self._saw_riff = True
        while True:
            if len(self._buf) < self._pos + 8:
                return b""
            chunk_id = bytes(self._buf[self._pos : self._pos + 4])
            size = struct.unpack_from("<I", self._buf, self._pos + 4)[0]
            if chunk_id == b"data":
                if self._fmt is None:
                    raise WavFormatError("data chunk before fmt chunk")
                self._header_done = True
                self.format = self._fmt
                payload = bytes(self._buf[self._pos + 8 :])
                self._buf.clear()
                return payload
            if size in (0, 0xFFFFFFFF) and chunk_id != b"fmt ":
                raise WavFormatError(f"cannot skip streaming chunk {chunk_id!r}")
            end = self._pos + 8 + size
            if len(self._buf) < end:
                return b""
            if chunk_id == b"fmt ":
                if size < 16:
                    raise WavFormatError("short fmt chunk")
                fmt_tag, channels, rate, _byte_rate, _align, bits = struct.unpack_from(
                    "<HHIIHH", self._buf, self._pos + 8
                )
                if fmt_tag not in (1, 0xFFFE):  # PCM or extensible
                    raise WavFormatError(f"unsupported WAV format tag {fmt_tag}")
                self._fmt = WavFormat(channels=channels, sample_rate=rate, bits_per_sample=bits)
            self._pos = end + (size & 1)


def wav_header(sample_rate: int, channels: int = 1, bits_per_sample: int = 16,
               data_size: Optional[int] = None) -> bytes:
    """Build a canonical 44-byte PCM WAV header. data_size None -> unknown length (streaming)."""
    block_align = channels * (bits_per_sample // 8)
    byte_rate = sample_rate * block_align
    if data_size is None:
        riff_size = 0xFFFFFFFF
        data_len = 0xFFFFFFFF
    else:
        riff_size = 36 + data_size
        data_len = data_size
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_size,
        b"WAVE",
        b"fmt ",
        16,
        1,
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        data_len,
    )


def canonical_pcm_from_wav(wav_bytes: bytes, sample_rate: int) -> bytes:
    """Extract PCM from a complete WAV and validate it is mono 16-bit at sample_rate."""
    parser = WavStreamParser()
    payload = parser.feed(wav_bytes)
    fmt = parser.format
    if fmt is None or not parser._header_done:
        raise WavFormatError("incomplete WAV bytes from upstream")
    if fmt.channels != 1 or fmt.bits_per_sample != 16 or fmt.sample_rate != sample_rate:
        raise WavFormatError(
            f"unexpected upstream WAV format: {fmt.channels}ch/{fmt.bits_per_sample}bit/{fmt.sample_rate}Hz "
            f"(expected 1ch/16bit/{sample_rate}Hz)"
        )
    return payload
