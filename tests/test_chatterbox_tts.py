import sys
from pathlib import Path
import numpy as np

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.anytran import tts


# ---------------------------------------------------------------------------
# Constants / availability flags
# ---------------------------------------------------------------------------

def test_chatterbox_default_model_constant():
    """_CHATTERBOX_DEFAULT_MODEL should point to the Chatterbox-Turbo repo."""
    assert tts._CHATTERBOX_DEFAULT_MODEL == "ResembleAI/chatterbox"


def test_chatterbox_availability_flags_exist():
    """CHATTERBOX_AVAILABLE / CHATTERBOX_MTL_AVAILABLE must exist as bools."""
    assert hasattr(tts, "CHATTERBOX_AVAILABLE")
    assert isinstance(tts.CHATTERBOX_AVAILABLE, bool)
    assert hasattr(tts, "CHATTERBOX_MTL_AVAILABLE")
    assert isinstance(tts.CHATTERBOX_MTL_AVAILABLE, bool)


def test_chatterbox_class_attributes_exist():
    """_ChatterboxTTS / _ChatterboxMultilingualTTS attributes must exist (may be None)."""
    assert hasattr(tts, "_ChatterboxTTS")
    assert hasattr(tts, "_ChatterboxMultilingualTTS")


def test_chatterbox_languages_set():
    """_CHATTERBOX_LANGUAGES should contain the 23 Chatterbox language codes."""
    expected = frozenset({
        "ar", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi",
        "it", "ja", "ko", "ms", "nl", "no", "pl", "pt", "ru", "sv",
        "sw", "tr", "zh",
    })
    assert tts._CHATTERBOX_LANGUAGES == expected


# ---------------------------------------------------------------------------
# _map_to_chatterbox_language
# ---------------------------------------------------------------------------

def test_map_to_chatterbox_language_english():
    assert tts._map_to_chatterbox_language("en") == "en"
    assert tts._map_to_chatterbox_language("en-US") == "en"
    assert tts._map_to_chatterbox_language("en-GB") == "en"


def test_map_to_chatterbox_language_none_defaults_to_english():
    assert tts._map_to_chatterbox_language(None) == "en"
    assert tts._map_to_chatterbox_language("") == "en"


def test_map_to_chatterbox_language_supported_codes():
    for code in ("ar", "da", "de", "el", "es", "fi", "fr", "he", "hi",
                 "it", "ja", "ko", "ms", "nl", "no", "pl", "pt", "ru",
                 "sv", "sw", "tr", "zh"):
        assert tts._map_to_chatterbox_language(code) == code


def test_map_to_chatterbox_language_unsupported_falls_back_to_english():
    assert tts._map_to_chatterbox_language("xx") == "en"
    assert tts._map_to_chatterbox_language("xyz") == "en"


def test_map_to_chatterbox_language_bcp47_with_region():
    assert tts._map_to_chatterbox_language("fr-CA") == "fr"
    assert tts._map_to_chatterbox_language("de-DE") == "de"
    assert tts._map_to_chatterbox_language("zh-CN") == "zh"


# ---------------------------------------------------------------------------
# chatterbox_tts – unavailable package
# ---------------------------------------------------------------------------

def test_chatterbox_tts_not_available_returns_false(tmp_path, monkeypatch):
    """chatterbox_tts returns False when chatterbox-tts package is not installed."""
    monkeypatch.setattr(tts, "CHATTERBOX_AVAILABLE", False)

    result = tts.chatterbox_tts(
        "Hello world",
        tts._CHATTERBOX_DEFAULT_MODEL,
        "en",
        str(tmp_path / "output.wav"),
        verbose=False,
    )

    assert result is False


# ---------------------------------------------------------------------------
# chatterbox_tts – with a fake engine (no reference audio)
# ---------------------------------------------------------------------------

def test_chatterbox_tts_without_reference_audio(tmp_path, monkeypatch):
    """chatterbox_tts synthesizes without voice cloning when reference_audio is None."""
    class FakeEngine:
        sr = 24000

        def generate(self, text, *args, **kwargs):
            return np.zeros((1, 24000), dtype=np.float32)

    def fake_load_engine(model_name, verbose=False, multilingual=False):
        return FakeEngine()

    monkeypatch.setattr(tts, "CHATTERBOX_AVAILABLE", True)
    monkeypatch.setattr(tts, "_chatterbox_model_cache", {})
    monkeypatch.setattr(tts, "_load_chatterbox_engine", fake_load_engine)

    result = tts.chatterbox_tts(
        "Hello world",
        tts._CHATTERBOX_DEFAULT_MODEL,
        "en",
        str(tmp_path / "output.wav"),
        reference_audio=None,
        verbose=False,
    )

    assert result is True
    assert (tmp_path / "output.wav").exists()


# ---------------------------------------------------------------------------
# chatterbox_tts – with reference audio (voice cloning)
# ---------------------------------------------------------------------------

def test_chatterbox_tts_with_reference_audio(tmp_path, monkeypatch):
    """chatterbox_tts performs voice cloning when reference_audio is provided."""
    received_kwargs = {}

    class FakeEngine:
        sr = 24000

        def generate(self, text, *args, **kwargs):
            received_kwargs.update(kwargs)
            return np.zeros((1, 24000), dtype=np.float32)

    def fake_load_engine(model_name, verbose=False, multilingual=False):
        return FakeEngine()

    monkeypatch.setattr(tts, "CHATTERBOX_AVAILABLE", True)
    monkeypatch.setattr(tts, "_chatterbox_model_cache", {})
    monkeypatch.setattr(tts, "_load_chatterbox_engine", fake_load_engine)

    ref_audio = (np.zeros(16000) * 32767).astype(np.int16)

    result = tts.chatterbox_tts(
        "Hello world",
        tts._CHATTERBOX_DEFAULT_MODEL,
        "en",
        str(tmp_path / "output.wav"),
        reference_audio=ref_audio,
        reference_sample_rate=16000,
        verbose=False,
    )

    assert result is True
    assert (tmp_path / "output.wav").exists()
    assert "audio_prompt_path" in received_kwargs
    assert "audio_prompt_path" in received_kwargs
    assert received_kwargs["audio_prompt_path"].endswith(".wav")


def test_chatterbox_tts_reference_audio_float_range(tmp_path, monkeypatch):
    """chatterbox_tts normalises float32 reference audio and cleans up temp files."""
    import os

    received_paths = []

    class FakeEngine:
        sr = 24000

        def generate(self, text, *args, **kwargs):
            received_paths.append(kwargs.get("audio_prompt_path"))
            return np.zeros((1, 16000), dtype=np.float32)

    def fake_load_engine(model_name, verbose=False, multilingual=False):
        return FakeEngine()

    monkeypatch.setattr(tts, "CHATTERBOX_AVAILABLE", True)
    monkeypatch.setattr(tts, "_chatterbox_model_cache", {})
    monkeypatch.setattr(tts, "_load_chatterbox_engine", fake_load_engine)

    ref_audio = np.random.uniform(-1.0, 1.0, 16000).astype(np.float32)

    result = tts.chatterbox_tts(
        "Test",
        tts._CHATTERBOX_DEFAULT_MODEL,
        "en",
        str(tmp_path / "out.wav"),
        reference_audio=ref_audio,
        reference_sample_rate=16000,
        verbose=False,
    )

    assert result is True
    assert len(received_paths) == 1
    # Temp reference file is cleaned up after the call
    assert not os.path.exists(received_paths[0])


# ---------------------------------------------------------------------------
# chatterbox_tts – multilingual model selection
# ---------------------------------------------------------------------------

def test_chatterbox_tts_uses_multilingual_model_when_available(tmp_path, monkeypatch):
    """When CHATTERBOX_MTL_AVAILABLE, the language is passed to generate()."""
    received_args = {}

    class FakeEngine:
        sr = 24000

        def generate(self, text, *args, **kwargs):
            received_args["language"] = args[0] if args else None
            return np.zeros((1, 16000), dtype=np.float32)

    def fake_load_engine(model_name, verbose=False, multilingual=False):
        assert multilingual is True
        return FakeEngine()

    monkeypatch.setattr(tts, "CHATTERBOX_AVAILABLE", True)
    monkeypatch.setattr(tts, "CHATTERBOX_MTL_AVAILABLE", True)
    monkeypatch.setattr(tts, "_ChatterboxMultilingualTTS", object)
    monkeypatch.setattr(tts, "_chatterbox_model_cache", {})
    monkeypatch.setattr(tts, "_load_chatterbox_engine", fake_load_engine)

    result = tts.chatterbox_tts(
        "Bonjour le monde",
        tts._CHATTERBOX_DEFAULT_MODEL,
        "fr",
        str(tmp_path / "out.wav"),
        verbose=False,
    )

    assert result is True
    assert received_args.get("language") == "fr"


def test_chatterbox_tts_default_model_used_when_none(tmp_path, monkeypatch):
    """chatterbox_tts uses _CHATTERBOX_DEFAULT_MODEL when voice_model is None."""
    loaded_models = []

    class FakeEngine:
        sr = 24000

        def generate(self, text, *args, **kwargs):
            return np.zeros((1, 16000), dtype=np.float32)

    def fake_load_engine(model_name, verbose=False, multilingual=False):
        loaded_models.append(model_name)
        return FakeEngine()

    monkeypatch.setattr(tts, "CHATTERBOX_AVAILABLE", True)
    monkeypatch.setattr(tts, "_chatterbox_model_cache", {})
    monkeypatch.setattr(tts, "_load_chatterbox_engine", fake_load_engine)

    tts.chatterbox_tts("Hello", None, "en", str(tmp_path / "out.wav"), verbose=False)

    assert loaded_models == [tts._CHATTERBOX_DEFAULT_MODEL]


def test_resolve_chatterbox_model_config_aliases():
    model, use_mtl = tts._resolve_chatterbox_model_config("turbo", "fr")
    assert model == tts._CHATTERBOX_DEFAULT_MODEL
    assert use_mtl is False

    model, use_mtl = tts._resolve_chatterbox_model_config("multilingual", "en")
    assert model == tts._CHATTERBOX_DEFAULT_MODEL
    assert use_mtl is True


def test_chatterbox_tts_turbo_alias_keeps_english_engine(tmp_path, monkeypatch):
    seen = {}

    class FakeEngine:
        sr = 24000

        def generate(self, text, *args, **kwargs):
            return np.zeros((1, 16000), dtype=np.float32)

    def fake_load_engine(model_name, verbose=False, multilingual=False):
        seen["model_name"] = model_name
        seen["multilingual"] = multilingual
        return FakeEngine()

    monkeypatch.setattr(tts, "CHATTERBOX_AVAILABLE", True)
    monkeypatch.setattr(tts, "_chatterbox_model_cache", {})
    monkeypatch.setattr(tts, "_load_chatterbox_engine", fake_load_engine)

    result = tts.chatterbox_tts(
        "Bonjour",
        "turbo",
        "fr",
        str(tmp_path / "out.wav"),
        verbose=False,
    )

    assert result is True
    assert seen["model_name"] == tts._CHATTERBOX_DEFAULT_MODEL
    assert seen["multilingual"] is False


# ---------------------------------------------------------------------------
# _load_chatterbox_engine – caching
# ---------------------------------------------------------------------------

def test_load_chatterbox_engine_uses_cache(monkeypatch):
    """_load_chatterbox_engine caches engines per (model, multilingual, device) key."""
    load_count = {"count": 0}

    class FakeChatterboxClass:
        @classmethod
        def from_pretrained(cls, device="cpu"):
            load_count["count"] += 1

            class FakeEngine:
                sr = 24000

                def generate(self, text, *args, **kwargs):
                    return np.zeros((1, 16000), dtype=np.float32)

            return FakeEngine()

    monkeypatch.setattr(tts, "_ChatterboxTTS", FakeChatterboxClass)
    monkeypatch.setattr(tts, "_chatterbox_model_cache", {})

    model_name = tts._CHATTERBOX_DEFAULT_MODEL

    engine1 = tts._load_chatterbox_engine(model_name)
    engine2 = tts._load_chatterbox_engine(model_name)
    assert load_count["count"] == 1
    assert engine1 is engine2

    # A different cache key (multilingual=True) must load separately.
    monkeypatch.setattr(tts, "_ChatterboxMultilingualTTS", FakeChatterboxClass)
    engine3 = tts._load_chatterbox_engine(model_name, multilingual=True)
    assert load_count["count"] == 2
    assert engine3 is not engine1


# ---------------------------------------------------------------------------
# synthesize_tts_pcm with chatterbox backend
# ---------------------------------------------------------------------------

def test_synthesize_tts_pcm_with_chatterbox_backend(tmp_path, monkeypatch):
    """synthesize_tts_pcm with chatterbox backend returns int16 PCM array."""
    import soundfile as sf

    def fake_chatterbox_tts(text, voice_model, output_lang, output_wav,
                            reference_audio=None, reference_sample_rate=16000,
                            verbose=False):
        audio = np.zeros(24000, dtype=np.float32)
        sf.write(output_wav, audio, 24000)
        return True

    monkeypatch.setattr(tts, "CHATTERBOX_AVAILABLE", True)
    monkeypatch.setattr(tts, "_chatterbox_model_cache", {})
    monkeypatch.setattr(tts, "chatterbox_tts", fake_chatterbox_tts)

    result = tts.synthesize_tts_pcm(
        "Hello world",
        rate=16000,
        output_lang="en",
        voice_backend="chatterbox",
        voice_model=tts._CHATTERBOX_DEFAULT_MODEL,
        verbose=False,
    )

    assert result is not None
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.int16


def test_synthesize_tts_pcm_chatterbox_replaces_non_chatterbox_model(monkeypatch):
    """synthesize_tts_pcm replaces non-chatterbox model names with the default."""
    import soundfile as sf

    loaded_models = []

    def fake_chatterbox_tts(text, voice_model, output_lang, output_wav,
                            reference_audio=None, reference_sample_rate=16000,
                            verbose=False):
        loaded_models.append(voice_model)
        audio = np.zeros(16000, dtype=np.float32)
        sf.write(output_wav, audio, 16000)
        return True

    monkeypatch.setattr(tts, "CHATTERBOX_AVAILABLE", True)
    monkeypatch.setattr(tts, "_chatterbox_model_cache", {})
    monkeypatch.setattr(tts, "chatterbox_tts", fake_chatterbox_tts)

    tts.synthesize_tts_pcm(
        "Hello world",
        rate=16000,
        output_lang="en",
        voice_backend="chatterbox",
        voice_model="en_US-lessac-medium",  # Piper model – should be replaced
        verbose=False,
    )

    assert len(loaded_models) == 1
    assert loaded_models[0] == tts._CHATTERBOX_DEFAULT_MODEL


# ---------------------------------------------------------------------------
# synthesize_tts_pcm_with_cloning with chatterbox backend and voice_match
# ---------------------------------------------------------------------------

def test_synthesize_tts_pcm_with_cloning_chatterbox_voice_match(monkeypatch):
    """synthesize_tts_pcm_with_cloning uses voice cloning when voice_match=True."""
    import soundfile as sf

    received_reference = []

    def fake_chatterbox_tts(text, voice_model, output_lang, output_wav,
                            reference_audio=None, reference_sample_rate=16000,
                            verbose=False):
        received_reference.append(reference_audio)
        audio = np.zeros(24000, dtype=np.float32)
        sf.write(output_wav, audio, 24000)
        return True

    monkeypatch.setattr(tts, "CHATTERBOX_AVAILABLE", True)
    monkeypatch.setattr(tts, "_chatterbox_model_cache", {})
    monkeypatch.setattr(tts, "chatterbox_tts", fake_chatterbox_tts)

    ref_audio = (np.random.randn(16000) * 32767).astype(np.int16)

    result = tts.synthesize_tts_pcm_with_cloning(
        "Hello world",
        rate=16000,
        output_lang="en",
        reference_audio=ref_audio,
        reference_sample_rate=16000,
        reference_text="This is the reference",
        voice_backend="chatterbox",
        voice_model=tts._CHATTERBOX_DEFAULT_MODEL,
        voice_match=True,
        verbose=False,
    )

    assert result is not None
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.int16
    assert len(received_reference) == 1
    assert received_reference[0] is not None


def test_synthesize_tts_pcm_with_cloning_chatterbox_no_voice_match(monkeypatch):
    """Without voice_match, synthesize_tts_pcm_with_cloning falls through to standard synthesis."""
    import soundfile as sf

    def fake_chatterbox_tts(text, voice_model, output_lang, output_wav,
                            reference_audio=None, reference_sample_rate=16000,
                            verbose=False):
        audio = np.zeros(24000, dtype=np.float32)
        sf.write(output_wav, audio, 24000)
        return True

    monkeypatch.setattr(tts, "CHATTERBOX_AVAILABLE", True)
    monkeypatch.setattr(tts, "_chatterbox_model_cache", {})
    monkeypatch.setattr(tts, "chatterbox_tts", fake_chatterbox_tts)

    result = tts.synthesize_tts_pcm_with_cloning(
        "Hello world",
        rate=16000,
        output_lang="en",
        reference_audio=None,
        voice_backend="chatterbox",
        voice_model=tts._CHATTERBOX_DEFAULT_MODEL,
        voice_match=False,
        verbose=False,
    )

    assert result is not None
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.int16