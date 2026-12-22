"""Configuration loading: environment, voices registry YAML."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Settings:
    """Runtime settings resolved from the environment."""

    backend_url: str = "http://127.0.0.1:8001/v1"
    api_key: str = ""
    voices_file: Path = field(default_factory=lambda: REPO_ROOT / "voices.yaml")
    ffmpeg: str = "ffmpeg"
    host: str = "127.0.0.1"
    port: int = 9091
    timeout: float = 300.0
    stt_timeout: float = 300.0
    stt_convert: bool = True
    stt_sample_rate: int = 16000
    sample_rate: int = 24000
    default_voice: Optional[str] = None
    default_llm_model: Optional[str] = None
    stt_default_model: Optional[str] = None
    log_level: str = "info"

    @classmethod
    def from_env(cls) -> "Settings":
        s = cls()
        s.backend_url = os.environ.get("OMLX_BASE_URL", s.backend_url).rstrip("/")
        s.api_key = os.environ.get("OMLX_API_KEY", "") or _read_omlx_key()
        if os.environ.get("VOICES_FILE"):
            s.voices_file = Path(os.environ["VOICES_FILE"]).expanduser()
        if os.environ.get("OMLX_AUDIO_PROXY_FFMPEG"):
            s.ffmpeg = os.environ["OMLX_AUDIO_PROXY_FFMPEG"]
        elif Path("/opt/homebrew/bin/ffmpeg").is_file() and not _which("ffmpeg"):
            s.ffmpeg = "/opt/homebrew/bin/ffmpeg"
        s.host = os.environ.get("HOST", s.host)
        s.port = int(os.environ.get("PORT", str(s.port)))
        s.timeout = float(os.environ.get("OMLX_TIMEOUT", str(s.timeout)))
        s.stt_timeout = float(os.environ.get("OMLX_STT_TIMEOUT", str(s.stt_timeout)))
        s.stt_convert = _env_bool("STT_CONVERT", s.stt_convert)
        s.stt_sample_rate = int(os.environ.get("STT_SAMPLE_RATE", str(s.stt_sample_rate)))
        s.sample_rate = int(os.environ.get("TTS_SAMPLE_RATE", str(s.sample_rate)))
        s.default_voice = os.environ.get("DEFAULT_VOICE", s.default_voice)
        s.stt_default_model = os.environ.get("STT_DEFAULT_MODEL", s.stt_default_model)
        s.log_level = os.environ.get("LOG_LEVEL", s.log_level)
        return s


def _which(name: str) -> Optional[str]:
    for d in os.environ.get("PATH", "").split(os.pathsep):
        p = Path(d) / name
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    return None


def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in {"1", "true", "yes", "on"}


def _read_omlx_key() -> str:
    """Fallback: read the main API key from oMLX's local settings when OMLX_API_KEY is unset."""
    try:
        settings = yaml.safe_load(
            (Path.home() / ".omlx" / "settings.json").read_text(encoding="utf-8")
        ) or {}
        auth = settings.get("auth") or {}
        return str(auth.get("api_key") or "")
    except (OSError, ValueError):
        return ""


def load_voices_document(path: Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        doc = yaml.safe_load(fh) or {}
    if not isinstance(doc, dict):
        raise ValueError(f"invalid voices file {path}: expected a mapping")
    return doc
