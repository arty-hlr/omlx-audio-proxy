"""Voice registry: named voices with per-language backend targets and reference clips."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

# Fields that may appear on a backend target entry and are forwarded to oMLX.
ENTRY_FIELDS = {
    "model",
    "voice",
    "ref_audio",
    "ref_text",
    "ref_text_file",
    "language",
    "instructions",
    "speed",
    "temperature",
    "top_k",
    "top_p",
    "repetition_penalty",
    "max_tokens",
    "cfg_scale",
    "streaming_interval",
}

_STRUCTURAL = {"model", "voice", "ref_audio", "ref_text", "ref_text_file", "language"}


class RegistryError(ValueError):
    """Invalid voice registry or unknown voice."""


@dataclass
class VoiceTarget:
    model: str
    voice: Optional[str] = None
    ref_audio_path: Optional[Path] = None
    ref_text: Optional[str] = None
    ref_text_file: Optional[Path] = None
    language: Optional[str] = None
    extras: Dict[str, Any] = field(default_factory=dict)
    ref_audio_b64: Optional[str] = field(default=None, repr=False)
    _ref_audio_mtime: Optional[float] = field(default=None, repr=False)
    _ref_text_loaded: bool = field(default=False, repr=False)

    def ensure_loaded(self) -> None:
        if self.ref_audio_path is not None and self.ref_audio_b64 is None:
            self.ref_audio_b64 = base64.b64encode(self.ref_audio_path.read_bytes()).decode("ascii")
            self._ref_audio_mtime = self.ref_audio_path.stat().st_mtime
        if not self._ref_text_loaded:
            if self.ref_text is None and self.ref_text_file is not None:
                self.ref_text = self.ref_text_file.read_text(encoding="utf-8").strip()
            self._ref_text_loaded = True


@dataclass
class VoiceProfile:
    name: str
    default: Optional[VoiceTarget]
    languages: Dict[str, VoiceTarget]

    def target_for(self, language: Optional[str]) -> VoiceTarget:
        if language:
            lang = language.lower()
            if lang in self.languages:
                return self.languages[lang]
            base = lang.split("-")[0]
            if base in self.languages:
                return self.languages[base]
        if self.default is not None:
            return self.default
        raise RegistryError(
            f"voice '{self.name}' has no target for language '{language}' and no default entry"
        )


def _resolve_path(raw: Optional[str], base_dir: Path) -> Optional[Path]:
    if not raw:
        return None
    p = Path(str(raw)).expanduser()
    if not p.is_absolute():
        p = (base_dir / p).resolve()
    return p


def parse_target(name: str, lang: str, raw: Any, base_dir: Path) -> VoiceTarget:
    if not isinstance(raw, dict):
        raise RegistryError(f"voice '{name}' ({lang}): entry must be a mapping")
    unknown = set(raw) - ENTRY_FIELDS
    if unknown:
        raise RegistryError(f"voice '{name}' ({lang}): unknown keys {sorted(unknown)}")
    model = str(raw.get("model") or "").strip()
    if not model:
        raise RegistryError(f"voice '{name}' ({lang}): 'model' is required")
    target = VoiceTarget(
        model=model,
        voice=str(raw["voice"]) if raw.get("voice") else None,
        ref_audio_path=_resolve_path(raw.get("ref_audio"), base_dir),
        ref_text=str(raw["ref_text"]) if raw.get("ref_text") else None,
        ref_text_file=_resolve_path(raw.get("ref_text_file"), base_dir),
        language=str(raw["language"]).lower() if raw.get("language") else None,
        extras={k: raw[k] for k in ENTRY_FIELDS - _STRUCTURAL if k in raw and raw[k] is not None},
    )
    if target.ref_audio_path is not None and not target.ref_audio_path.is_file():
        raise RegistryError(f"voice '{name}' ({lang}): ref_audio not found: {target.ref_audio_path}")
    if target.ref_audio_path is not None and target.ref_text is None and target.ref_text_file is None:
        raise RegistryError(f"voice '{name}' ({lang}): ref_text or ref_text_file is required with ref_audio")
    return target


class VoiceRegistry:
    def __init__(self, profiles: Dict[str, VoiceProfile], default_voice: Optional[str] = None):
        self.profiles = profiles
        self.default_voice = default_voice or (next(iter(profiles)) if len(profiles) == 1 else None)

    @classmethod
    def from_document(cls, doc: Dict[str, Any], base_dir: Path) -> "VoiceRegistry":
        raw_voices = doc.get("voices") or {}
        if not isinstance(raw_voices, dict) or not raw_voices:
            raise RegistryError("voices file must define a non-empty 'voices' mapping")
        profiles: Dict[str, VoiceProfile] = {}
        for name, body in raw_voices.items():
            if not isinstance(body, dict):
                raise RegistryError(f"voice '{name}': must be a mapping with default/languages")
            lang_raw = body.get("languages") or {}
            if not isinstance(lang_raw, dict):
                raise RegistryError(f"voice '{name}': languages must be a mapping")
            default_raw = body.get("default")
            default = parse_target(name, "default", default_raw, base_dir) if default_raw is not None else None
            languages = {
                str(lang).lower(): parse_target(name, str(lang), target, base_dir)
                for lang, target in lang_raw.items()
            }
            if default is None and not languages:
                raise RegistryError(f"voice '{name}': needs a default entry or languages")
            profiles[str(name)] = VoiceProfile(str(name), default, languages)
        default_voice = doc.get("default_voice")
        return cls(profiles, str(default_voice) if default_voice else None)

    @classmethod
    def from_file(cls, path: "Path") -> "VoiceRegistry":
        from .config import load_voices_document

        doc = load_voices_document(path)
        return cls.from_document(doc, Path(path).resolve().parent)

    def get(self, name: str) -> VoiceProfile:
        if name not in self.profiles:
            raise RegistryError(
                f"Unknown voice '{name}'. Available: {', '.join(self.names()) or '(none)'}"
            )
        return self.profiles[name]

    def names(self) -> List[str]:
        return sorted(self.profiles)

    def describe(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for name, prof in self.profiles.items():
            langs = set(prof.languages)
            if prof.default is not None:
                langs.add("default")
            models = {t.model for t in prof.languages.values()}
            if prof.default is not None:
                models.add(prof.default.model)
            out[name] = {"languages": sorted(langs), "models": sorted(models)}
        return out
