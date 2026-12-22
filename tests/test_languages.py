from omlx_audio_proxy.languages import LanguageRun, resolve_runs, split_runs, split_sentences


def test_split_sentences_preserves_text():
    text = "Hello world. How are you? Bonjour!\nNew line here. Trailing"
    parts = split_sentences(text)
    assert "".join(parts) == text
    assert [p.strip() for p in parts] == [
        "Hello world.",
        "How are you?",
        "Bonjour!",
        "New line here.",
        "Trailing",
    ]


def test_split_runs_merges_consecutive_same_language():
    def detector(sentence: str):
        return "fr" if "bonjour" in sentence.lower() or "merci" in sentence.lower() else "en"

    text = "First sentence. Second sentence. Bonjour toi. Merci bien. Back to English."
    runs = split_runs(text, detector)
    assert [(r.language, r.text) for r in runs] == [
        ("en", "First sentence. Second sentence. "),
        ("fr", "Bonjour toi. Merci bien. "),
        ("en", "Back to English."),
    ]
    assert "".join(r.text for r in runs) == text


def test_short_sentence_inherits_neighbor_language():
    def detector(sentence: str):
        stripped = sentence.strip().lower()
        if stripped in {"ok.", "1, 2, 3."}:
            return None
        return "de" if "hallo" in stripped else "en"

    runs = split_runs("Hello there. OK. Hallo Welt. 1, 2, 3.", detector)
    assert [(r.language, r.text) for r in runs] == [
        ("en", "Hello there. OK. "),
        ("de", "Hallo Welt. 1, 2, 3."),
    ]


def test_forced_language_skips_detection():
    runs = split_runs("Hello. Bonjour.", lambda _s: "en", forced_language="FR")
    assert runs == [LanguageRun("fr", "Hello. Bonjour.")]


def test_empty_text():
    assert resolve_runs("   ") == []


def test_detection_when_library_installed():
    import pytest

    from omlx_audio_proxy.languages import _get_langid, _get_lingua

    if _get_lingua() is None and _get_langid() is None:
        pytest.skip("no language detection backend installed")
    from omlx_audio_proxy.languages import detect_language

    assert detect_language("Hello, how are you doing today?") == "en"
    assert detect_language("Bonjour, comment allez-vous aujourd'hui ?") == "fr"
    assert detect_language("Guten Morgen, wie geht es Ihnen heute?") == "de"
    assert detect_language("OK.") is None
