import io
import math
import struct

import pytest
from fastapi.testclient import TestClient

from omlx_audio_proxy.app import create_app
from omlx_audio_proxy.config import Settings
from omlx_audio_proxy.wavutil import wav_header


def _tone_pcm(duration_s=0.25, rate=24000):
    n = int(duration_s * rate)
    return b"".join(struct.pack("<h", int(4000 * math.sin(2 * math.pi * 220 * i / rate))) for i in range(n))


def _make_wav(pcm=None):
    pcm = pcm if pcm is not None else _tone_pcm()
    return wav_header(24000, 1, 16, len(pcm)) + pcm


class FakeBackend:
    def __init__(self):
        self.calls = []
        self.transcribe_calls = []
        self.fail = None

    async def synthesize(self, payload, timeout=None):
        self.calls.append(payload)
        if self.fail:
            from omlx_audio_proxy.backend import BackendError

            raise BackendError(400, self.fail)
        return _make_wav()

    async def stream_speech(self, payload, timeout=None):
        self.calls.append(payload)
        if self.fail:
            from omlx_audio_proxy.backend import BackendError

            raise BackendError(400, self.fail)
        wav = _make_wav()
        for i in range(0, len(wav), 100):
            yield wav[i : i + 100]

    async def transcribe(self, form_fields, file_bytes, filename, content_type):
        import httpx

        self.transcribe_calls.append((form_fields, file_bytes, filename, content_type))
        return httpx.Response(200, content=b'{"text":"hi"}', headers={"content-type": "application/json"})

    async def close(self):
        pass


def _app(tmp_path, monkeypatch):
    ref = tmp_path / "ref.wav"
    ref.write_bytes(_make_wav(_tone_pcm(0.05)))
    doc = {
        "default_voice": "sky",
        "stt": {"default_model": "Qwen3-ASR-1.7B-8bit"},
        "voices": {
            "sky": {
                "default": {"model": "OmniVoice-bf16", "ref_audio": str(ref), "ref_text": "hello"},
                "languages": {
                    "fr": {"model": "Voxtral", "voice": "fr_female"},
                    "de": {"model": "OmniVoice-bf16", "ref_audio": str(ref), "ref_text": "hallo"},
                },
            }
        },
    }
    import yaml
    vf = tmp_path / "voices.yaml"
    vf.write_text(yaml.safe_dump(doc))
    import os, shutil
    ffmpeg = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    settings = Settings(backend_url="http://127.0.0.1:9/v1", voices_file=vf, api_key="x", ffmpeg=ffmpeg)
    app = create_app(settings)
    fake = FakeBackend()
    app.state.backend = fake
    return app, fake


def test_voices_endpoint(tmp_path, monkeypatch):
    app, _ = _app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        r = client.get("/v1/audio/voices")
        assert r.status_code == 200
        data = r.json()
        assert data["voices"] == ["sky"]
        assert "fr" in data["details"]["sky"]["languages"]


def test_speech_wav_uses_refs(tmp_path, monkeypatch):
    app, fake = _app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        r = client.post("/v1/audio/speech", json={"model": "x", "input": "Hello there.", "voice": "sky"})
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("audio/wav")
        assert r.headers["x-audio-sample-rate"] == "24000"
        assert r.content[:4] == b"RIFF"
    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call["model"] == "OmniVoice-bf16"
    assert call["ref_text"] == "hello"
    assert call["ref_audio"]
    assert "stream" not in call


def test_speech_mp3(tmp_path, monkeypatch):
    app, fake = _app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        r = client.post("/v1/audio/speech", json={"input": "Hello.", "voice": "sky", "response_format": "mp3"})
        assert r.status_code == 200
        assert r.headers["content-type"] == "audio/mpeg"
        assert len(r.content) > 50
        # ID3 tag or MPEG frame sync
        assert r.content[:3] == b"ID3" or r.content[0] == 0xFF


def test_speech_pcm_raw(tmp_path, monkeypatch):
    app, fake = _app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        r = client.post("/v1/audio/speech", json={"input": "Hello.", "voice": "sky", "response_format": "pcm"})
        assert r.status_code == 200
        assert r.headers["content-type"] == "audio/pcm"
        assert len(r.content) == len(_tone_pcm())


def test_speech_stream_pcm(tmp_path, monkeypatch):
    app, fake = _app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        with client.stream("POST", "/v1/audio/speech",
                           json={"input": "Hello.", "voice": "sky", "response_format": "pcm", "stream": True}) as r:
            assert r.status_code == 200
            assert r.headers["content-type"] == "audio/pcm"
            body = b"".join(r.iter_bytes())
        assert len(body) == len(_tone_pcm())
    assert fake.calls[0]["stream"] is True


def test_language_routing_splits_runs(tmp_path, monkeypatch):
    app, fake = _app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        r = client.post("/v1/audio/speech", json={
            "input": "Hello there. Bonjour tout le monde, comment allez-vous ?",
            "voice": "sky",
        })
        assert r.status_code == 200
    assert len(fake.calls) == 2
    assert fake.calls[0]["model"] == "OmniVoice-bf16"
    assert fake.calls[0]["language"] == "en"
    assert fake.calls[1]["model"] == "Voxtral"
    assert "voice" in fake.calls[1] and fake.calls[1]["voice"] == "fr_female"
    assert fake.calls[1]["input"].strip().startswith("Bonjour")


def test_unknown_voice_without_model_is_400(tmp_path, monkeypatch):
    app, _ = _app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        r = client.post("/v1/audio/speech", json={"input": "Hello.", "voice": "nobody"})
        assert r.status_code == 400


def test_passthrough_with_model(tmp_path, monkeypatch):
    app, fake = _app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        r = client.post("/v1/audio/speech", json={
            "model": "Voxtral-4B-TTS-2603-mlx-4bit", "input": "Hello.", "voice": "casual_male",
        })
        assert r.status_code == 200
    call = fake.calls[0]
    assert call["model"] == "Voxtral-4B-TTS-2603-mlx-4bit"
    assert call["voice"] == "casual_male"


def test_unsupported_format(tmp_path, monkeypatch):
    app, _ = _app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        r = client.post("/v1/audio/speech", json={"input": "Hi.", "voice": "sky", "response_format": "aac"})
        assert r.status_code == 400


def test_transcriptions_forwards_and_converts(tmp_path, monkeypatch):
    app, fake = _app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        r = client.post("/v1/audio/transcriptions",
                        files={"file": ("clip.wav", _make_wav(), "audio/wav")},
                        data={"model": "Qwen3-ASR-1.7B-8bit"})
        assert r.status_code == 200
        assert r.json() == {"text": "hi"}
    fields, audio, filename, ctype = fake.transcribe_calls[0]
    assert fields["model"] == "Qwen3-ASR-1.7B-8bit"
    assert filename == "audio.wav"
    assert audio[:4] == b"RIFF"


def test_transcriptions_default_model(tmp_path, monkeypatch):
    app, fake = _app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        r = client.post("/v1/audio/transcriptions",
                        files={"file": ("clip.wav", _make_wav(), "audio/wav")})
        assert r.status_code == 200
    assert fake.transcribe_calls[0][0]["model"] == "Qwen3-ASR-1.7B-8bit"


def test_backend_error_maps_to_http(tmp_path, monkeypatch):
    app, fake = _app(tmp_path, monkeypatch)
    fake.fail = "Unknown model 'x'"
    with TestClient(app) as client:
        r = client.post("/v1/audio/speech", json={"input": "Hi.", "voice": "sky"})
        assert r.status_code == 400
        assert "Unknown model" in r.json()["detail"]
