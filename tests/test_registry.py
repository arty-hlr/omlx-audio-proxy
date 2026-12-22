import base64
from pathlib import Path

import pytest

from omlx_audio_proxy.registry import RegistryError, VoiceRegistry

REF_TEXT = "Reference transcript."


def _write_ref(tmp_path: Path) -> Path:
    wav = tmp_path / "ref.wav"
    wav.write_bytes(b"RIFF....WAVEfake")
    return wav


def _doc(tmp_path: Path):
    ref = _write_ref(tmp_path)
    return {
        "default_voice": "sky",
        "voices": {
            "sky": {
                "default": {
                    "model": "OmniVoice-bfloat16",
                    "ref_audio": str(ref),
                    "ref_text": REF_TEXT,
                },
                "languages": {
                    "de": {"model": "Voxtral-4B-TTS-2603-mlx-4bit", "voice": "neutral_male"},
                },
            }
        },
    }


def test_registry_resolves_default_and_language(tmp_path):
    reg = VoiceRegistry.from_document(_doc(tmp_path), tmp_path)
    assert reg.names() == ["sky"]
    assert reg.default_voice == "sky"
    profile = reg.get("sky")
    assert profile.target_for("en").model == "OmniVoice-bfloat16"
    assert profile.target_for("de").model == "Voxtral-4B-TTS-2603-mlx-4bit"
    assert profile.target_for("fr-FR").model == "OmniVoice-bfloat16"
    assert profile.target_for(None).model == "OmniVoice-bfloat16"


def test_registry_loads_ref_audio_base64(tmp_path):
    reg = VoiceRegistry.from_document(_doc(tmp_path), tmp_path)
    target = reg.get("sky").target_for("en")
    target.ensure_loaded()
    assert target.ref_audio_b64 == base64.b64encode((tmp_path / "ref.wav").read_bytes()).decode()
    assert target.ref_text == REF_TEXT


def test_registry_rejects_unknown_voice(tmp_path):
    reg = VoiceRegistry.from_document(_doc(tmp_path), tmp_path)
    with pytest.raises(RegistryError, match="Unknown voice"):
        reg.get("nope")


def test_registry_rejects_unknown_key(tmp_path):
    doc = _doc(tmp_path)
    doc["voices"]["sky"]["default"]["bogus"] = 1
    with pytest.raises(RegistryError, match="unknown keys"):
        VoiceRegistry.from_document(doc, tmp_path)


def test_registry_requires_ref_text_with_ref_audio(tmp_path):
    doc = _doc(tmp_path)
    del doc["voices"]["sky"]["default"]["ref_text"]
    with pytest.raises(RegistryError, match="ref_text"):
        VoiceRegistry.from_document(doc, tmp_path)


def test_registry_rejects_missing_ref_file(tmp_path):
    doc = _doc(tmp_path)
    doc["voices"]["sky"]["default"]["ref_audio"] = str(tmp_path / "missing.wav")
    with pytest.raises(RegistryError, match="ref_audio not found"):
        VoiceRegistry.from_document(doc, tmp_path)
