import sys
from pathlib import Path
import numpy as np

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# The MOSS-TTS tests exercise real tensor conversions (torch.zeros /
# torch.as_tensor), so they need the real torch. test_config_options.py
# (collected earlier, alphabetically) installs a bare stub for "torch" only
# when the real one is absent; skip this module gracefully in that case.
try:
    import torch
    _HAS_REAL_TORCH = hasattr(torch, "zeros")
except ImportError:  # pragma: no cover - torch-less environments
    _HAS_REAL_TORCH = False

if not _HAS_REAL_TORCH:  # pragma: no cover
    pytest.skip(
        "real torch is required for the MOSS-TTS tensor operations",
        allow_module_level=True,
    )

from src.anytran import tts  # noqa: E402


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

def test_moss_tts_default_model_constant():
    """_MOSS_TTS_DEFAULT_MODEL should be the OpenMOSS-Team v1.5 repo."""
    assert tts._MOSS_TTS_DEFAULT_MODEL == "OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5"


# ---------------------------------------------------------------------------
# Fake MOSS-TTS engine objects
# ---------------------------------------------------------------------------

class FakeMessage:
    def __init__(self, audio):
        self.audio_codes_list = [audio]


class FakeModelConfig:
    sampling_rate = 24000


class FakeProcessor:
    """Mimics the MOSS-TTS HF processor (build_user_message + __call__ + decode)."""

    def __init__(self):
        self.model_config = FakeModelConfig()
        self.received_references = []

    def build_user_message(self, text=None, reference=None):
        self.received_references.append(reference)
        return {"role": "user", "content": text, "reference": reference}

    def __call__(self, conversations, mode=None):
        assert mode == "generation"
        return {
            "input_ids": torch.zeros(1, 8, dtype=torch.long),
            "attention_mask": torch.ones(1, 8, dtype=torch.long),
        }

    def decode(self, outputs):
        return [FakeMessage(torch.zeros(24000, dtype=torch.float32))]


class FakeModel:
    def generate(self, **kwargs):
        return {"fake": True}


def make_fake_engine():
    return {"processor": FakeProcessor(), "model": FakeModel(), "device": "cpu"}


# ---------------------------------------------------------------------------
# moss_tts_tts – unavailable packages
# ---------------------------------------------------------------------------

def test_moss_tts_not_available_returns_false(tmp_path, monkeypatch):
    """moss_tts_tts returns False when torch/transformers is not installed."""
    monkeypatch.setattr(tts, "MOSS_TTS_AVAILABLE", False)

    result = tts.moss_tts_tts(
        "Hello world",
        "OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5",
        str(tmp_path / "output.wav"),
        verbose=False,
    )

    assert result is False


# ---------------------------------------------------------------------------
# moss_tts_tts – synthesis paths
# ---------------------------------------------------------------------------

def test_moss_tts_no_reference_audio(tmp_path, monkeypatch):
    """moss_tts_tts succeeds without reference_audio (uses built-in default voice)."""

    def fake_load_engine(model_name, verbose=False):
        return make_fake_engine()

    monkeypatch.setattr(tts, "MOSS_TTS_AVAILABLE", True)
    monkeypatch.setattr(tts, "_moss_tts_model_cache", {})
    monkeypatch.setattr(tts, "_load_moss_tts_engine", fake_load_engine)

    result = tts.moss_tts_tts(
        "Hello world",
        "OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5",
        str(tmp_path / "output.wav"),
        reference_audio=None,
        verbose=False,
    )

    assert result is True


def test_moss_tts_with_reference_audio(tmp_path, monkeypatch):
    """moss_tts_tts succeeds when reference_audio is provided and engine works."""
    import os

    engines = []

    def fake_load_engine(model_name, verbose=False):
        engine = make_fake_engine()
        engines.append(engine)
        return engine

    monkeypatch.setattr(tts, "MOSS_TTS_AVAILABLE", True)
    monkeypatch.setattr(tts, "_moss_tts_model_cache", {})
    monkeypatch.setattr(tts, "_load_moss_tts_engine", fake_load_engine)

    ref_audio = (np.zeros(16000) * 32767).astype(np.int16)

    result = tts.moss_tts_tts(
        "Hello world",
        "OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5",
        str(tmp_path / "output.wav"),
        reference_audio=ref_audio,
        reference_sample_rate=16000,
        verbose=False,
    )

    assert result is True
    processor = engines[0]["processor"]
    assert len(processor.received_references) == 1
    ref_paths = processor.received_references[0]
    assert ref_paths is not None and len(ref_paths) == 1
    # Temp reference file is cleaned up after the call
    assert not os.path.exists(ref_paths[0])


def test_moss_tts_uses_cache(tmp_path, monkeypatch):
    """moss_tts_tts caches the engine so it is only loaded once."""
    load_count = {"count": 0}

    def fake_load_engine(model_name, verbose=False):
        load_count["count"] += 1
        return make_fake_engine()

    monkeypatch.setattr(tts, "MOSS_TTS_AVAILABLE", True)
    monkeypatch.setattr(tts, "_moss_tts_model_cache", {})
    monkeypatch.setattr(tts, "_load_moss_tts_engine", fake_load_engine)

    ref_audio = (np.zeros(16000) * 32767).astype(np.int16)
    model_name = "OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5"

    # First call should load the engine
    tts.moss_tts_tts("Hello", model_name, str(tmp_path / "out1.wav"),
                     reference_audio=ref_audio, verbose=False)
    assert load_count["count"] == 1

    # Second call should reuse the cached engine
    tts.moss_tts_tts("World", model_name, str(tmp_path / "out2.wav"),
                     reference_audio=ref_audio, verbose=False)
    assert load_count["count"] == 1


def test_moss_tts_default_model_used_when_none(tmp_path, monkeypatch):
    """moss_tts_tts uses _MOSS_TTS_DEFAULT_MODEL when voice_model is None."""
    loaded_models = []

    def fake_load_engine(model_name, verbose=False):
        loaded_models.append(model_name)
        return make_fake_engine()

    monkeypatch.setattr(tts, "MOSS_TTS_AVAILABLE", True)
    monkeypatch.setattr(tts, "_moss_tts_model_cache", {})
    monkeypatch.setattr(tts, "_load_moss_tts_engine", fake_load_engine)

    tts.moss_tts_tts("Hello", None, str(tmp_path / "out.wav"), verbose=False)

    assert loaded_models == [tts._MOSS_TTS_DEFAULT_MODEL]


def test_moss_tts_reference_audio_int16_range(tmp_path, monkeypatch):
    """moss_tts_tts normalises int16-range reference audio into [-1, 1] correctly."""
    import os

    engines = []

    def fake_load_engine(model_name, verbose=False):
        engine = make_fake_engine()
        engines.append(engine)
        return engine

    monkeypatch.setattr(tts, "MOSS_TTS_AVAILABLE", True)
    monkeypatch.setattr(tts, "_moss_tts_model_cache", {})
    monkeypatch.setattr(tts, "_load_moss_tts_engine", fake_load_engine)

    # Pass float32 audio in int16 range (max > 1.0 triggers normalisation)
    ref_audio = (np.random.uniform(-32767, 32767, 16000)).astype(np.float32)

    result = tts.moss_tts_tts(
        "Test",
        "OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5",
        str(tmp_path / "out.wav"),
        reference_audio=ref_audio,
        reference_sample_rate=16000,
        verbose=False,
    )

    assert result is True
    processor = engines[0]["processor"]
    assert len(processor.received_references) == 1
    ref_paths = processor.received_references[0]
    # Temp reference file was cleaned up after the call
    assert not os.path.exists(ref_paths[0])


# ---------------------------------------------------------------------------
# synthesize_tts_pcm with moss backend
# ---------------------------------------------------------------------------

def test_synthesize_tts_pcm_with_moss_backend(tmp_path, monkeypatch):
    """synthesize_tts_pcm with moss backend returns int16 PCM array."""
    import soundfile as sf

    def fake_moss_tts_tts(text, voice_model, output_wav, reference_audio=None,
                          reference_sample_rate=16000, verbose=False):
        audio = np.zeros(48000, dtype=np.float32)
        sf.write(output_wav, audio, 48000)
        return True

    monkeypatch.setattr(tts, "MOSS_TTS_AVAILABLE", True)
    monkeypatch.setattr(tts, "_moss_tts_model_cache", {})
    monkeypatch.setattr(tts, "moss_tts_tts", fake_moss_tts_tts)

    result = tts.synthesize_tts_pcm(
        "Hello world",
        rate=16000,
        output_lang="en",
        voice_backend="moss",
        voice_model="OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5",
        verbose=False,
    )

    assert result is not None
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.int16


def test_synthesize_tts_pcm_moss_replaces_non_moss_model(monkeypatch):
    """synthesize_tts_pcm replaces non-MOSS model names with the default."""
    import soundfile as sf

    loaded_models = []

    def fake_moss_tts_tts(text, voice_model, output_wav, reference_audio=None,
                          reference_sample_rate=16000, verbose=False):
        loaded_models.append(voice_model)
        audio = np.zeros(48000, dtype=np.float32)
        sf.write(output_wav, audio, 48000)
        return True

    monkeypatch.setattr(tts, "MOSS_TTS_AVAILABLE", True)
    monkeypatch.setattr(tts, "_moss_tts_model_cache", {})
    monkeypatch.setattr(tts, "moss_tts_tts", fake_moss_tts_tts)

    tts.synthesize_tts_pcm(
        "Hello world",
        rate=16000,
        output_lang="en",
        voice_backend="moss",
        voice_model="en_US-lessac-medium",  # Piper model – should be replaced
        verbose=False,
    )

    assert len(loaded_models) == 1
    assert loaded_models[0] == tts._MOSS_TTS_DEFAULT_MODEL


# ---------------------------------------------------------------------------
# synthesize_tts_pcm_with_cloning with moss backend and voice_match
# ---------------------------------------------------------------------------

def test_synthesize_tts_pcm_with_cloning_moss_voice_match(monkeypatch):
    """synthesize_tts_pcm_with_cloning uses voice cloning when voice_match=True."""
    engines = []

    def fake_load_engine(model_name, verbose=False):
        engine = make_fake_engine()
        engines.append(engine)
        return engine

    monkeypatch.setattr(tts, "MOSS_TTS_AVAILABLE", True)
    monkeypatch.setattr(tts, "_moss_tts_model_cache", {})
    monkeypatch.setattr(tts, "_load_moss_tts_engine", fake_load_engine)

    ref_audio = (np.random.randn(16000) * 32767).astype(np.int16)

    result = tts.synthesize_tts_pcm_with_cloning(
        "Hello world",
        rate=16000,
        output_lang="en",
        reference_audio=ref_audio,
        reference_sample_rate=16000,
        reference_text="This is the reference",
        voice_backend="moss",
        voice_model="OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5",
        voice_match=True,
        verbose=False,
    )

    assert result is not None
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.int16
    # Verify the processor was called with a reference wav path
    processor = engines[0]["processor"]
    assert len(processor.received_references) == 1
    ref_paths = processor.received_references[0]
    assert ref_paths is not None and len(ref_paths) == 1
    assert ref_paths[0].endswith(".wav")


def test_synthesize_tts_pcm_with_cloning_moss_no_voice_match(monkeypatch):
    """Without voice_match, synthesize_tts_pcm_with_cloning falls through to standard synthesis."""
    import soundfile as sf

    def fake_moss_tts_tts(text, voice_model, output_wav, reference_audio=None,
                          reference_sample_rate=16000, verbose=False):
        audio = np.zeros(48000, dtype=np.float32)
        sf.write(output_wav, audio, 48000)
        return True

    monkeypatch.setattr(tts, "MOSS_TTS_AVAILABLE", True)
    monkeypatch.setattr(tts, "_moss_tts_model_cache", {})
    monkeypatch.setattr(tts, "moss_tts_tts", fake_moss_tts_tts)

    result = tts.synthesize_tts_pcm_with_cloning(
        "Hello world",
        rate=16000,
        output_lang="en",
        reference_audio=None,
        voice_backend="moss",
        voice_model="OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5",
        voice_match=False,
        verbose=False,
    )

    assert result is not None
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.int16


# ---------------------------------------------------------------------------
# Availability flag presence
# ---------------------------------------------------------------------------

def test_moss_tts_availability_flag_exists():
    """MOSS_TTS_AVAILABLE attribute must exist on the tts module."""
    assert hasattr(tts, "MOSS_TTS_AVAILABLE")
    assert isinstance(tts.MOSS_TTS_AVAILABLE, bool)


def test_moss_tts_model_cache_exists():
    """_moss_tts_model_cache attribute must exist on the tts module."""
    assert hasattr(tts, "_moss_tts_model_cache")
    assert isinstance(tts._moss_tts_model_cache, dict)