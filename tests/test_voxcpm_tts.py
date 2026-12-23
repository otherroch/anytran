"""Tests for the VoxCPM 2 voice backend (``--voice-backend voxcpm``).

Covers:
- module-level constants / availability flag / sample-rate helper
- ``_load_voxcpm_engine`` graceful failure when unavailable
- ``voxcpm_tts`` reference-only and prompt (reference_text) cloning modes,
  default-voice synthesis, and failure when unavailable
- dispatch in ``synthesize_tts_pcm`` (non-cloning) and
  ``synthesize_tts_pcm_with_cloning`` (cloning + standard paths)

No real model download or GPU is required: engine loading and
``generate()`` are mocked.
"""

import os
import sys

import numpy as np
import pytest
import soundfile as sf

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.anytran import tts


@pytest.fixture(autouse=True)
def clean_voxcpm_cache():
    tts._voxcpm_model_cache.clear()
    yield
    tts._voxcpm_model_cache.clear()


def _fake_generate(self, **kwargs):
    """Pretend VoxCPM returned 48 kHz float audio, echoing the call."""
    self.calls.append(kwargs)
    return np.linspace(-0.5, 0.5, 480, dtype=np.float32)


class FakeVoxCPM:
    """Stand-in for ``voxcpm.VoxCPM`` used by the loader and ``voxcpm_tts``."""

    tts_model = None
    generate = _fake_generate

    def __init__(self):
        self.calls = []

    @staticmethod
    def from_pretrained(model_id, **kwargs):
        engine = FakeVoxCPM()
        engine.model_id = model_id
        engine.from_pretrained_kwargs = kwargs
        # Mirror VoxCPM 2's 48 kHz output sample rate.
        engine.tts_model = type("Inner", (), {"sample_rate": 48000})()
        return engine


def _reference_audio():
    return np.linspace(-0.5, 0.5, 160, dtype=np.float32)


def _write_wav_48k(path, samples=480):
    sf.write(path, np.linspace(-0.5, 0.5, samples, dtype=np.float32), 48000)


def data_size(path):
    data, _sr = sf.read(path)
    return data.size


class TestVoxCPMConstants:
    def test_default_model(self):
        assert tts._VOXCPM_DEFAULT_MODEL == "openbmb/VoxCPM2"

    def test_default_sample_rate(self):
        assert tts._VOXCPM_DEFAULT_SAMPLE_RATE == 48000

    def test_availability_flag_is_bool(self):
        assert isinstance(tts.VOXCPM_AVAILABLE, bool)


class TestOutputSampleRate:
    def test_reads_inner_model_sample_rate(self):
        class Inner:
            sample_rate = 44100

        class Engine:
            tts_model = Inner()

        assert tts._voxcpm_output_sample_rate(Engine()) == 44100

    def test_falls_back_when_missing(self):
        assert tts._voxcpm_output_sample_rate(object()) == 48000

    def test_falls_back_on_non_numeric(self):
        class Inner:
            sample_rate = "not-a-number"

        class Engine:
            tts_model = Inner()

        assert tts._voxcpm_output_sample_rate(Engine()) == 48000

    def test_reads_out_sample_rate_fallback(self):
        """_voxcpm_output_sample_rate also checks out_sample_rate attribute."""
        class Inner:
            out_sample_rate = 44100

        class Engine:
            tts_model = Inner()

        assert tts._voxcpm_output_sample_rate(Engine()) == 44100


class TestLoadVoxCPMEngine:
    def test_returns_none_when_unavailable(self, monkeypatch):
        monkeypatch.setattr(tts, "VOXCPM_AVAILABLE", False)
        assert tts._load_voxcpm_engine("openbmb/VoxCPM2") is None

    def test_loads_via_from_pretrained(self, monkeypatch):
        monkeypatch.setattr(tts, "VOXCPM_AVAILABLE", True)
        monkeypatch.setattr(tts, "_VoxCPM", FakeVoxCPM)
        engine = tts._load_voxcpm_engine("openbmb/VoxCPM2")
        assert isinstance(engine, FakeVoxCPM)
        assert engine.model_id == "openbmb/VoxCPM2"

    def test_loads_with_default_model_when_none(self, monkeypatch):
        monkeypatch.setattr(tts, "VOXCPM_AVAILABLE", True)
        monkeypatch.setattr(tts, "_VoxCPM", FakeVoxCPM)
        engine = tts._load_voxcpm_engine(None)
        assert engine.model_id == tts._VOXCPM_DEFAULT_MODEL

    def test_returns_none_on_load_failure(self, monkeypatch):
        class Broken:
            @staticmethod
            def from_pretrained(*args, **kwargs):
                raise RuntimeError("download failed")

        monkeypatch.setattr(tts, "VOXCPM_AVAILABLE", True)
        monkeypatch.setattr(tts, "_VoxCPM", Broken)
        assert tts._load_voxcpm_engine("openbmb/VoxCPM2") is None

    def test_passes_load_denoiser_false_by_default(self, monkeypatch):
        """_load_voxcpm_engine forwards load_denoiser=False to from_pretrained."""
        received_kwargs = {}

        class Capturing(FakeVoxCPM):
            @staticmethod
            def from_pretrained(model_id, **kwargs):
                received_kwargs.update(kwargs)
                return FakeVoxCPM.from_pretrained(model_id, **kwargs)

        monkeypatch.setattr(tts, "VOXCPM_AVAILABLE", True)
        monkeypatch.setattr(tts, "_VoxCPM", Capturing)
        tts._load_voxcpm_engine("openbmb/VoxCPM2")
        assert received_kwargs.get("load_denoiser") is False


class TestVoxCPMTTs:
    def _patch_available(self, monkeypatch):
        monkeypatch.setattr(tts, "VOXCPM_AVAILABLE", True)
        monkeypatch.setattr(tts, "_VoxCPM", FakeVoxCPM)

    def test_returns_false_when_unavailable(self, tmp_path, monkeypatch):
        monkeypatch.setattr(tts, "VOXCPM_AVAILABLE", False)
        assert tts.voxcpm_tts("hello", "openbmb/VoxCPM2", "en", str(tmp_path / "o.wav")) is False

    def test_default_voice_writes_wav(self, tmp_path, monkeypatch):
        self._patch_available(monkeypatch)
        out = tmp_path / "out.wav"
        assert tts.voxcpm_tts("hello", "openbmb/VoxCPM2", "en", str(out)) is True
        data, sr = sf.read(str(out))
        assert sr == 48000
        assert data.size == 480

    def test_defaults_model_when_none(self, tmp_path, monkeypatch):
        self._patch_available(monkeypatch)
        assert tts.voxcpm_tts("hello", None, "en", str(tmp_path / "o.wav")) is True
        assert list(tts._voxcpm_model_cache) == [tts._VOXCPM_DEFAULT_MODEL]

    def test_reuses_cached_engine(self, tmp_path, monkeypatch):
        self._patch_available(monkeypatch)
        tts.voxcpm_tts("hello", "openbmb/VoxCPM2", "en", str(tmp_path / "a.wav"))
        assert tts.voxcpm_tts("world", "openbmb/VoxCPM2", "en", str(tmp_path / "b.wav")) is True
        assert len(tts._voxcpm_model_cache) == 1

    def test_reference_only_cloning(self, tmp_path, monkeypatch):
        self._patch_available(monkeypatch)
        out = tmp_path / "cloned.wav"
        ok = tts.voxcpm_tts(
            "hello", "openbmb/VoxCPM2", "en", str(out),
            reference_audio=_reference_audio(), reference_sample_rate=16000,
        )
        assert ok is True
        engine = tts._voxcpm_model_cache["openbmb/VoxCPM2"]
        assert len(engine.calls) == 1
        call = engine.calls[0]
        assert call["text"] == "hello"
        assert "reference_wav_path" in call
        assert "prompt_wav_path" not in call
        assert "prompt_text" not in call
        assert data_size(str(out)) == 480

    def test_prompt_mode_when_reference_text(self, tmp_path, monkeypatch):
        self._patch_available(monkeypatch)
        out = tmp_path / "prompt.wav"
        ok = tts.voxcpm_tts(
            "hello", "openbmb/VoxCPM2", "en", str(out),
            reference_audio=_reference_audio(), reference_sample_rate=16000,
            reference_text="the reference transcript",
        )
        assert ok is True
        call = tts._voxcpm_model_cache["openbmb/VoxCPM2"].calls[0]
        # Ultimate cloning: both prompt and reference kwargs must be set
        # (VoxCPM 2 API recommendation for best timbre similarity)
        assert call["prompt_wav_path"].endswith(".wav")
        assert call["prompt_text"] == "the reference transcript"
        assert "reference_wav_path" in call
        assert call["reference_wav_path"] == call["prompt_wav_path"]

    def test_int16_reference_audio(self, tmp_path, monkeypatch):
        self._patch_available(monkeypatch)
        ok = tts.voxcpm_tts(
            "hello", "openbmb/VoxCPM2", "en", str(tmp_path / "i16.wav"),
            reference_audio=np.linspace(-10000, 10000, 160, dtype=np.int16),
            reference_sample_rate=16000,
        )
        assert ok is True

    def test_failure_when_loader_returns_none(self, tmp_path, monkeypatch):
        monkeypatch.setattr(tts, "VOXCPM_AVAILABLE", True)
        monkeypatch.setattr(tts, "_load_voxcpm_engine", lambda *a, **kw: None)
        assert tts.voxcpm_tts("hello", "openbmb/VoxCPM2", "en", str(tmp_path / "o.wav")) is False



class TestSynthesizeDispatch:
    def _mock_voxcpm_tts(self, monkeypatch):
        def fake_voxcpm_tts(text, voice_model, output_lang, output_wav, **kwargs):
            _write_wav_48k(output_wav)
            fake_voxcpm_tts.calls.append(
                {"text": text, "voice_model": voice_model, "output_lang": output_lang, **kwargs}
            )
            return True

        fake_voxcpm_tts.calls = []
        monkeypatch.setattr(tts, "voxcpm_tts", fake_voxcpm_tts)
        return fake_voxcpm_tts

    def test_standard_synthesis(self, monkeypatch):
        fake = self._mock_voxcpm_tts(monkeypatch)
        result = tts.synthesize_tts_pcm(
            "hello world", 16000, "en", voice_backend="voxcpm", voice_model="openbmb/VoxCPM2"
        )
        assert result is not None
        assert result.dtype == np.int16
        assert fake.calls[0]["voice_model"] == "openbmb/VoxCPM2"

    def test_standard_replaces_piper_default_model(self, monkeypatch):
        fake = self._mock_voxcpm_tts(monkeypatch)
        tts.synthesize_tts_pcm(
            "hello world", 16000, "en", voice_backend="voxcpm",
            voice_model="en_US-lessac-medium",
        )
        assert fake.calls[0]["voice_model"] == tts._VOXCPM_DEFAULT_MODEL

    def test_cloning_dispatch(self, monkeypatch):
        fake = self._mock_voxcpm_tts(monkeypatch)
        result = tts.synthesize_tts_pcm_with_cloning(
            "hello world", 16000, "en",
            reference_audio=_reference_audio(), reference_sample_rate=16000,
            reference_text="reference transcript",
            voice_backend="voxcpm", voice_model="openbmb/VoxCPM2", voice_match=True,
        )
        assert result is not None
        assert result.dtype == np.int16
        call = fake.calls[0]
        assert call["reference_text"] == "reference transcript"
        assert np.array_equal(call["reference_audio"], _reference_audio())

    def test_cloning_without_reference_falls_through(self, monkeypatch):
        fake = self._mock_voxcpm_tts(monkeypatch)
        # No reference audio: cloning branch must not fire, standard
        # dispatch via synthesize_tts_pcm should be used instead.
        result = tts.synthesize_tts_pcm_with_cloning(
            "hello world", 16000, "en",
            voice_backend="voxcpm", voice_model="openbmb/VoxCPM2", voice_match=True,
        )
        assert result is not None
        assert "reference_audio" not in fake.calls[0]

