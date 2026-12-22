"""Sentence-level language detection and language-run splitting."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

_SENTENCE_END = re.compile(r'[.!?\u3002\uff01\uff1f\u2026]+[\"\')\]\u00bb\u201d\u2019]*(\s+)|\n+')
_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)

Detector = Callable[[str], Optional[str]]


@dataclass(frozen=True)
class LanguageRun:
    language: Optional[str]
    text: str


def split_sentences(text: str) -> List[str]:
    """Split text into sentence chunks, preserving every character (whitespace stays attached)."""
    if not text:
        return []
    chunks: List[str] = []
    start = 0
    for m in _SENTENCE_END.finditer(text):
        end = m.end()
        if text[start:end].strip():
            chunks.append(text[start:end])
        start = end
    if start < len(text):
        tail = text[start:]
        if tail.strip():
            chunks.append(tail)
    return chunks or ([text] if text.strip() else [])


_MIN_CONFIDENCE = 0.08
_MIN_RATIO = 1.4

_lingua_detector = None
_lingua_tried = False
_langid_mod = None
_langid_tried = False


def _get_lingua():
    global _lingua_detector, _lingua_tried
    if not _lingua_tried:
        _lingua_tried = True
        try:
            from lingua import LanguageDetectorBuilder  # type: ignore

            _lingua_detector = LanguageDetectorBuilder.from_all_languages().build()
        except Exception:
            _lingua_detector = None
    return _lingua_detector


def _get_langid():
    global _langid_mod, _langid_tried
    if not _langid_tried:
        _langid_tried = True
        try:
            import py3langid  # type: ignore

            _langid_mod = py3langid
        except Exception:
            _langid_mod = None
    return _langid_mod


def _lingua_detect(text: str) -> Optional[str]:
    det = _get_lingua()
    if det is None:
        return None
    try:
        values = det.compute_language_confidence_values(text)
    except Exception:
        return None
    if not values:
        return None
    top = values[0]
    second = values[1] if len(values) > 1 else None
    if top.value < _MIN_CONFIDENCE:
        return None
    if second is not None and second.value > 0 and top.value / second.value < _MIN_RATIO:
        return None
    return top.language.iso_code_639_1.name.lower()


def _langid_detect(text: str) -> Optional[str]:
    mod = _get_langid()
    if mod is None:
        return None
    try:
        lang, _score = mod.classify(text)
    except Exception:
        return None
    if not lang:
        return None
    lang = str(lang).lower().split("-")[0]
    return lang if lang != "nn" else "no"


def detect_language(text: str) -> Optional[str]:
    if len(_LETTER.findall(text)) < 2:
        return None
    if _get_lingua() is not None:
        return _lingua_detect(text)
    return _langid_detect(text)


def split_runs(
    text: str,
    detector: Detector = detect_language,
    forced_language: Optional[str] = None,
) -> List[LanguageRun]:
    """Return consecutive same-language sentence runs. Whitespace is fully preserved."""
    if forced_language:
        return [LanguageRun(forced_language.lower(), text)] if text.strip() else []
    sentences = split_sentences(text)
    if not sentences:
        return []
    labels: List[Optional[str]] = []
    last: Optional[str] = None
    for sentence in sentences:
        lang = detector(sentence)
        # too-short / ambiguous sentence inherits the previous language
        if lang is None:
            lang = last
        if lang is not None:
            last = lang
        labels.append(lang)
    # leading short sentences inherit from the next labelled sentence
    pending: List[int] = []
    for i, lang in enumerate(labels):
        if lang is None:
            pending.append(i)
            continue
        for j in pending:
            labels[j] = lang
        pending = []
    runs: List[LanguageRun] = []
    for sentence, lang in zip(sentences, labels):
        if runs and runs[-1].language == lang:
            runs[-1] = LanguageRun(lang, runs[-1].text + sentence)
        else:
            runs.append(LanguageRun(lang, sentence))
    return runs


def resolve_runs(
    text: str,
    forced_language: Optional[str] = None,
    detector: Detector = detect_language,
) -> List[LanguageRun]:
    if forced_language:
        return split_runs(text, detector, forced_language)
    return split_runs(text, detector)
