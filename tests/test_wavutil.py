import pytest

from omlx_audio_proxy.wavutil import WavFormatError, WavStreamParser, wav_header


def test_stream_parser_handles_arbitrary_chunking():
    pcm = bytes(range(256)) * 20
    wav = wav_header(24000, 1, 16, None) + pcm  # streaming header with unknown sizes
    parser = WavStreamParser()
    out = bytearray()
    for i in range(0, len(wav), 7):  # deliberately awkward boundaries
        out.extend(parser.feed(wav[i : i + 7]))
    assert parser.format is not None
    assert parser.format.channels == 1
    assert parser.format.sample_rate == 24000
    assert parser.format.bits_per_sample == 16
    assert bytes(out) == pcm


def test_stream_parser_rejects_non_wav():
    parser = WavStreamParser()
    with pytest.raises(WavFormatError):
        parser.feed(b"ID3notawavfile" * 4)


def test_stream_parser_skips_extra_chunks():
    fmt_chunk = b"fmt " + (16).to_bytes(4, "little") + (1).to_bytes(2, "little") + (1).to_bytes(2, "little") + (24000).to_bytes(4, "little") + (48000).to_bytes(4, "little") + (2).to_bytes(2, "little") + (16).to_bytes(2, "little")
    list_chunk = b"LIST" + (4).to_bytes(4, "little") + b"INFO"
    body = fmt_chunk + list_chunk + b"data" + (0xFFFFFFFF).to_bytes(4, "little") + b"PAYLOAD"
    wav = b"RIFF" + (0).to_bytes(4, "little") + b"WAVE" + body
    parser = WavStreamParser()
    assert parser.feed(wav) == b"PAYLOAD"
    assert parser.format.sample_rate == 24000


def test_wav_header_roundtrip():
    header = wav_header(24000, 1, 16, 1000)
    assert len(header) == 44
    assert header[:4] == b"RIFF"
    assert header[36:40] == b"data"
    assert int.from_bytes(header[40:44], "little") == 1000
