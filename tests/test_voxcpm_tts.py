import sys
from pathlib import Path
import numpy as np

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.anytran import tts


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

def test_voxcpm_default_model_constant():
    """_VOXCPM_DEFAULT_MODEL should be the openbmb/VoxCPM2 repo."""
    assert tts._VOXCPM_DEFAULT_MODEL == "openbmb/VoxCPM2"


# ---------------------------------------------------------------------------
# voxcpm_tts – unavailable package
# ---------------------------------------------------------------------------

def test_voxcpm_tts_not_available_returns_false(tmp_path, monkeypatch):
    """voxcpm_tts returns False when voxcpm package is not installed."""
    monkeypatch.setattr(tts, "VOXCPM_AVAILABLE", False)

    result = tts.voxcpm_tts(
        "Hello world",
        "openbmb/VoxCPM2",
        str(tmp_path / "output.wav"),
        verbose=False,
    )

    assert result is False


# ---------------------------------------------------------------------------
# voxcpm_tts – synthesis paths
# ---------------------------------------------------------------------------

def test_voxcpm_tts_no_reference_audio(tmp_path, monkeypatch):
    """voxcpm_tts succeeds without reference_audio (uses built-in default voice)."""
    class FakeVoxCPMModel:
        sample_rate = 48000

    class FakeEngine:
        def __init__(self):
            self.tts_model = FakeVoxCPMModel()

        def generate(self, text=None, reference_wav_path=None):
            assert reference_wav_path is None
            return np.zeros(48000, dtype=np.float32)

    def fake_load_engine(model_name, verbose=False):
        return FakeEngine()

    monkeypatch.setattr(tts, "VOXCPM_AVAILABLE", True)
    monkeypatch.setattr(tts, "_voxcpm_model_cache", {})
    monkeypatch.setattr(tts, "_load_voxcpm_engine", fake_load_engine)

    result = tts.voxcpm_tts(
        "Hello world",
        "openbmb/VoxCPM2",
        str(tmp_path / "output.wav"),
        reference_audio=None,
        verbose=False,
    )

    assert result is True


def test_voxcpm_tts_with_reference_audio(tmp_path, monkeypatch):
    """voxcpm_tts succeeds when reference_audio is provided and engine works."""
    import os

    received_reference_paths = []

    class FakeVoxCPMModel:
        sample_rate = 48000

    class FakeEngine:
        def __init__(self):
            self.tts_model = FakeVoxCPMModel()

        def generate(self, text=None, reference_wav_path=None):
            received_reference_paths.append(reference_wav_path)
            return np.zeros(48000, dtype=np.float32)

    def fake_load_engine(model_name, verbose=False):
        return FakeEngine()

    monkeypatch.setattr(tts, "VOXCPM_AVAILABLE", True)
    monkeypatch.setattr(tts, "_voxcpm_model_cache", {})
    monkeypatch.setattr(tts, "_load_voxcpm_engine", fake_load_engine)

    ref_audio = (np.zeros(16000) * 32767).astype(np.int16)

    result = tts.voxcpm_tts(
        "Hello world",
        "openbmb/VoxCPM2",
        str(tmp_path / "output.wav"),
        reference_audio=ref_audio,
        reference_sample_rate=16000,
        verbose=False,
    )

    assert result is True
    assert len(received_reference_paths) == 1
    # Temp reference file is cleaned up after the call
    assert not os.path.exists(received_reference_paths[0])


def test_voxcpm_tts_with_reference_text_uses_prompt_kwargs(tmp_path, monkeypatch):
    """voxcpm_tts forwards reference_text when prompt kwargs are supported."""
    received_prompt_text = []
    received_prompt_wav = []
    received_reference_wav = []

    class FakeVoxCPMModel:
        sample_rate = 48000

    class FakeEngine:
        def __init__(self):
            self.tts_model = FakeVoxCPMModel()

        def generate(self, text=None, reference_wav_path=None, prompt_wav_path=None, prompt_text=None):
            received_reference_wav.append(reference_wav_path)
            received_prompt_wav.append(prompt_wav_path)
            received_prompt_text.append(prompt_text)
            return np.zeros(48000, dtype=np.float32)

    def fake_load_engine(model_name, verbose=False):
        return FakeEngine()

    monkeypatch.setattr(tts, "VOXCPM_AVAILABLE", True)
    monkeypatch.setattr(tts, "_voxcpm_model_cache", {})
    monkeypatch.setattr(tts, "_load_voxcpm_engine", fake_load_engine)

    ref_audio = (np.random.randn(16000) * 32767).astype(np.int16)
    result = tts.voxcpm_tts(
        "Hello world",
        "openbmb/VoxCPM2",
        str(tmp_path / "output.wav"),
        reference_audio=ref_audio,
        reference_sample_rate=16000,
        reference_text="Reference transcript",
        verbose=False,
    )

    assert result is True
    assert received_reference_wav == received_prompt_wav
    assert received_prompt_text == ["Reference transcript"]


def test_voxcpm_tts_legacy_speaker_audio_api(tmp_path, monkeypatch):
    """voxcpm_tts supports legacy VoxCPM APIs that accept speaker_audio."""
    speaker_audio_calls = []
    speaker_text_calls = []

    class FakeVoxCPMModel:
        sample_rate = 48000

    class FakeEngine:
        def __init__(self):
            self.tts_model = FakeVoxCPMModel()

        def generate(self, text=None, speaker_audio=None, speaker_text=None):
            speaker_audio_calls.append(speaker_audio)
            speaker_text_calls.append(speaker_text)
            return np.zeros(48000, dtype=np.float32)

    def fake_load_engine(model_name, verbose=False):
        return FakeEngine()

    monkeypatch.setattr(tts, "VOXCPM_AVAILABLE", True)
    monkeypatch.setattr(tts, "_voxcpm_model_cache", {})
    monkeypatch.setattr(tts, "_load_voxcpm_engine", fake_load_engine)

    ref_audio = (np.random.randn(16000) * 32767).astype(np.int16)
    result = tts.voxcpm_tts(
        "Hello world",
        "openbmb/VoxCPM2",
        str(tmp_path / "output.wav"),
        reference_audio=ref_audio,
        reference_sample_rate=16000,
        reference_text="Legacy transcript",
        verbose=False,
    )

    assert result is True
    assert len(speaker_audio_calls) == 1
    assert speaker_audio_calls[0] is not None
    assert speaker_audio_calls[0].dtype == np.float32
    assert speaker_text_calls == ["Legacy transcript"]


def test_voxcpm_tts_uses_cache(tmp_path, monkeypatch):
    """voxcpm_tts caches the engine so it is only loaded once."""
    load_count = {"count": 0}

    class FakeVoxCPMModel:
        sample_rate = 48000

    class FakeEngine:
        def __init__(self):
            self.tts_model = FakeVoxCPMModel()

        def generate(self, text=None, reference_wav_path=None):
            return np.zeros(48000, dtype=np.float32)

    def fake_load_engine(model_name, verbose=False):
        load_count["count"] += 1
        return FakeEngine()

    monkeypatch.setattr(tts, "VOXCPM_AVAILABLE", True)
    monkeypatch.setattr(tts, "_voxcpm_model_cache", {})
    monkeypatch.setattr(tts, "_load_voxcpm_engine", fake_load_engine)

    ref_audio = (np.zeros(16000) * 32767).astype(np.int16)
    model_name = "openbmb/VoxCPM2"

    # First call should load the engine
    tts.voxcpm_tts("Hello", model_name, str(tmp_path / "out1.wav"),
                     reference_audio=ref_audio, verbose=False)
    assert load_count["count"] == 1

    # Second call should reuse the cached engine
    tts.voxcpm_tts("World", model_name, str(tmp_path / "out2.wav"),
                     reference_audio=ref_audio, verbose=False)
    assert load_count["count"] == 1


def test_voxcpm_tts_default_model_used_when_none(tmp_path, monkeypatch):
    """voxcpm_tts uses _VOXCPM_DEFAULT_MODEL when voice_model is None."""
    loaded_models = []

    class FakeVoxCPMModel:
        sample_rate = 48000

    class FakeEngine:
        def __init__(self):
            self.tts_model = FakeVoxCPMModel()

        def generate(self, text=None, reference_wav_path=None):
            return np.zeros(48000, dtype=np.float32)

    def fake_load_engine(model_name, verbose=False):
        loaded_models.append(model_name)
        return FakeEngine()

    monkeypatch.setattr(tts, "VOXCPM_AVAILABLE", True)
    monkeypatch.setattr(tts, "_voxcpm_model_cache", {})
    monkeypatch.setattr(tts, "_load_voxcpm_engine", fake_load_engine)

    tts.voxcpm_tts("Hello", None, str(tmp_path / "out.wav"), verbose=False)

    assert loaded_models == [tts._VOXCPM_DEFAULT_MODEL]


def test_voxcpm_tts_reference_audio_int16_range(tmp_path, monkeypatch):
    """voxcpm_tts normalises int16-range reference audio into [-1, 1] correctly."""
    import os

    received_paths = []

    class FakeVoxCPMModel:
        sample_rate = 48000

    class FakeEngine:
        def __init__(self):
            self.tts_model = FakeVoxCPMModel()

        def generate(self, text=None, reference_wav_path=None):
            received_paths.append(reference_wav_path)
            return np.zeros(48000, dtype=np.float32)

    def fake_load_engine(model_name, verbose=False):
        return FakeEngine()

    monkeypatch.setattr(tts, "VOXCPM_AVAILABLE", True)
    monkeypatch.setattr(tts, "_voxcpm_model_cache", {})
    monkeypatch.setattr(tts, "_load_voxcpm_engine", fake_load_engine)

    # Pass float32 audio in int16 range (max > 1.0 triggers normalisation)
    ref_audio = (np.random.uniform(-32767, 32767, 16000)).astype(np.float32)

    result = tts.voxcpm_tts(
        "Test",
        "openbmb/VoxCPM2",
        str(tmp_path / "out.wav"),
        reference_audio=ref_audio,
        reference_sample_rate=16000,
        verbose=False,
    )

    assert result is True
    assert len(received_paths) == 1
    # Temp reference file was cleaned up after the call
    assert not os.path.exists(received_paths[0])


# ---------------------------------------------------------------------------
# synthesize_tts_pcm with voxcpm backend
# ---------------------------------------------------------------------------

def test_synthesize_tts_pcm_with_voxcpm_backend(tmp_path, monkeypatch):
    """synthesize_tts_pcm with voxcpm backend returns int16 PCM array."""
    import soundfile as sf

    def fake_voxcpm_tts(text, voice_model, output_wav, reference_audio=None,
                        reference_sample_rate=16000, verbose=False):
        audio = np.zeros(48000, dtype=np.float32)
        sf.write(output_wav, audio, 48000)
        return True

    monkeypatch.setattr(tts, "VOXCPM_AVAILABLE", True)
    monkeypatch.setattr(tts, "_voxcpm_model_cache", {})
    monkeypatch.setattr(tts, "voxcpm_tts", fake_voxcpm_tts)

    result = tts.synthesize_tts_pcm(
        "Hello world",
        rate=16000,
        output_lang="en",
        voice_backend="voxcpm",
        voice_model="openbmb/VoxCPM2",
        verbose=False,
    )

    assert result is not None
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.int16


def test_synthesize_tts_pcm_voxcpm_replaces_non_voxcpm_model(monkeypatch):
    """synthesize_tts_pcm replaces non-VoxCPM model names with the default."""
    import soundfile as sf

    loaded_models = []

    def fake_voxcpm_tts(text, voice_model, output_wav, reference_audio=None,
                        reference_sample_rate=16000, verbose=False):
        loaded_models.append(voice_model)
        audio = np.zeros(48000, dtype=np.float32)
        sf.write(output_wav, audio, 48000)
        return True

    monkeypatch.setattr(tts, "VOXCPM_AVAILABLE", True)
    monkeypatch.setattr(tts, "_voxcpm_model_cache", {})
    monkeypatch.setattr(tts, "voxcpm_tts", fake_voxcpm_tts)

    tts.synthesize_tts_pcm(
        "Hello world",
        rate=16000,
        output_lang="en",
        voice_backend="voxcpm",
        voice_model="en_US-lessac-medium",  # Piper model – should be replaced
        verbose=False,
    )

    assert len(loaded_models) == 1
    assert loaded_models[0] == tts._VOXCPM_DEFAULT_MODEL


# ---------------------------------------------------------------------------
# synthesize_tts_pcm_with_cloning with voxcpm backend and voice_match
# ---------------------------------------------------------------------------

def test_synthesize_tts_pcm_with_cloning_voxcpm_voice_match(monkeypatch):
    """synthesize_tts_pcm_with_cloning uses voice cloning when voice_match=True."""
    received_reference = []
    received_prompt = []
    received_prompt_text = []

    class FakeVoxCPMModel:
        sample_rate = 48000

    class FakeEngine:
        def __init__(self):
            self.tts_model = FakeVoxCPMModel()

        def generate(self, text=None, reference_wav_path=None, prompt_wav_path=None, prompt_text=None):
            received_reference.append(reference_wav_path)
            received_prompt.append(prompt_wav_path)
            received_prompt_text.append(prompt_text)
            return np.zeros(48000, dtype=np.float32)

    def fake_load_engine(model_name, verbose=False):
        return FakeEngine()

    monkeypatch.setattr(tts, "VOXCPM_AVAILABLE", True)
    monkeypatch.setattr(tts, "_voxcpm_model_cache", {})
    monkeypatch.setattr(tts, "_load_voxcpm_engine", fake_load_engine)

    ref_audio = (np.random.randn(16000) * 32767).astype(np.int16)

    result = tts.synthesize_tts_pcm_with_cloning(
        "Hello world",
        rate=16000,
        output_lang="en",
        reference_audio=ref_audio,
        reference_sample_rate=16000,
        reference_text="This is the reference",
        voice_backend="voxcpm",
        voice_model="openbmb/VoxCPM2",
        voice_match=True,
        verbose=False,
    )

    assert result is not None
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.int16
    # Verify the engine was called with a reference wav path
    assert len(received_reference) == 1
    assert received_reference[0].endswith(".wav")
    assert received_prompt == received_reference
    assert received_prompt_text == ["This is the reference"]


def test_synthesize_tts_pcm_with_cloning_voxcpm_no_voice_match(monkeypatch):
    """Without voice_match, synthesize_tts_pcm_with_cloning falls through to standard synthesis."""
    import soundfile as sf

    def fake_voxcpm_tts(text, voice_model, output_wav, reference_audio=None,
                        reference_sample_rate=16000, verbose=False):
        audio = np.zeros(48000, dtype=np.float32)
        sf.write(output_wav, audio, 48000)
        return True

    monkeypatch.setattr(tts, "VOXCPM_AVAILABLE", True)
    monkeypatch.setattr(tts, "_voxcpm_model_cache", {})
    monkeypatch.setattr(tts, "voxcpm_tts", fake_voxcpm_tts)

    result = tts.synthesize_tts_pcm_with_cloning(
        "Hello world",
        rate=16000,
        output_lang="en",
        reference_audio=None,
        voice_backend="voxcpm",
        voice_model="openbmb/VoxCPM2",
        voice_match=False,
        verbose=False,
    )

    assert result is not None
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.int16


# ---------------------------------------------------------------------------
# Availability flag presence
# ---------------------------------------------------------------------------

def test_voxcpm_availability_flag_exists():
    """VOXCPM_AVAILABLE attribute must exist on the tts module."""
    assert hasattr(tts, "VOXCPM_AVAILABLE")
    assert isinstance(tts.VOXCPM_AVAILABLE, bool)


def test_voxcpm_class_attribute_exists():
    """_VoxCPM attribute must exist on the tts module (may be None)."""
    assert hasattr(tts, "_VoxCPM")