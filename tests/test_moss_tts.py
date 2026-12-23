import os
import sys
from pathlib import Path

import numpy as np

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.anytran import tts


# ---------------------------------------------------------------------------
# Fakes mirroring the upstream MOSS-TTS processor / model API
# ---------------------------------------------------------------------------

class FakeTensor:
    """Minimal stand-in for a torch tensor in processor batches."""

    def to(self, device):
        return self


class FakeDecodedMessage:
    def __init__(self, audio):
        self.audio_codes_list = [audio]


class FakeProcessor:
    def __init__(self, audio=None, sample_rate=24000):
        self.calls = []
        self.reference_existed = []
        self.audio = (
            np.zeros(sample_rate, dtype=np.float32) if audio is None else audio
        )

        class _Config:
            sampling_rate = sample_rate

        self.model_config = _Config()

    def build_user_message(self, **kwargs):
        self.calls.append(kwargs)
        ref = kwargs.get("reference")
        if ref:
            self.reference_existed.append(os.path.exists(ref[0]))
        return {"kwargs": kwargs}

    def __call__(self, messages, mode=None):
        assert mode == "generation"
        return {"input_ids": FakeTensor(), "attention_mask": FakeTensor()}

    def decode(self, outputs):
        return [FakeDecodedMessage(self.audio)]


class FakeModel:
    def __init__(self):
        self.generate_kwargs = None

    def generate(self, **kwargs):
        self.generate_kwargs = kwargs
        return object()


def make_engine(processor=None, model=None):
    return (model if model is not None else FakeModel(),
            processor if processor is not None else FakeProcessor(),
            "cpu")


# ---------------------------------------------------------------------------
# Constants / language mapping
# ---------------------------------------------------------------------------

def test_moss_tts_default_model_constant():
    """_MOSS_TTS_DEFAULT_MODEL should be the OpenMOSS-Team/MOSS-TTS-v1.5 repo."""
    assert tts._MOSS_TTS_DEFAULT_MODEL == "OpenMOSS-Team/MOSS-TTS-v1.5"


@pytest.mark.parametrize("code,expected", [
    ("en", "English"), ("fr", "French"), ("de", "German"), ("zh", "Chinese"),
    ("zh-CN", "Chinese"), ("yue", "Cantonese"), ("ja", "Japanese"),
    ("vi", "Vietnamese"),
])
def test_map_to_moss_tts_language(code, expected):
    assert tts._map_to_moss_tts_language(code) == expected


@pytest.mark.parametrize("code", [None, "", "xx", "unknown-lang"])
def test_map_to_moss_tts_language_unknown_returns_none(code):
    assert tts._map_to_moss_tts_language(code) is None


# ---------------------------------------------------------------------------
# moss_tts – unavailable package
# ---------------------------------------------------------------------------

def test_moss_tts_not_available_returns_false(tmp_path, monkeypatch):
    """moss_tts returns False when torch/transformers/torchaudio are missing."""
    monkeypatch.setattr(tts, "MOSS_TTS_AVAILABLE", False)

    result = tts.moss_tts(
        "Hello world",
        "OpenMOSS-Team/MOSS-TTS-v1.5",
        "en",
        str(tmp_path / "output.wav"),
        verbose=False,
    )

    assert result is False


def test_moss_tts_loader_returns_none(tmp_path, monkeypatch):
    """moss_tts returns False when the engine fails to load."""
    monkeypatch.setattr(tts, "MOSS_TTS_AVAILABLE", True)
    monkeypatch.setattr(tts, "_moss_tts_model_cache", {})
    monkeypatch.setattr(tts, "_load_moss_tts_engine", lambda name, verbose=False: None)

    result = tts.moss_tts(
        "Hello world",
        "OpenMOSS-Team/MOSS-TTS-v1.5",
        "en",
        str(tmp_path / "output.wav"),
        verbose=False,
    )

    assert result is False


# ---------------------------------------------------------------------------
# moss_tts – synthesis paths
# ---------------------------------------------------------------------------

def test_moss_tts_no_reference_audio(tmp_path, monkeypatch):
    """moss_tts succeeds without reference_audio (default voice, language tag)."""
    import soundfile as sf

    processor = FakeProcessor()
    monkeypatch.setattr(tts, "MOSS_TTS_AVAILABLE", True)
    monkeypatch.setattr(tts, "_moss_tts_model_cache", {})
    monkeypatch.setattr(tts, "_load_moss_tts_engine", lambda name, verbose=False: make_engine(processor))

    result = tts.moss_tts(
        "Hello world",
        "OpenMOSS-Team/MOSS-TTS-v1.5",
        "fr",
        str(tmp_path / "output.wav"),
        reference_audio=None,
        verbose=False,
    )

    assert result is True
    assert len(processor.calls) == 1
    assert processor.calls[0]["text"] == "Hello world"
    assert processor.calls[0]["language"] == "French"
    assert "reference" not in processor.calls[0]
    data, sr = sf.read(str(tmp_path / "output.wav"))
    assert sr == 24000
    assert data.ndim == 1


def test_moss_tts_unknown_language_omits_tag(tmp_path, monkeypatch):
    """Unknown language codes are passed through without a language tag."""
    processor = FakeProcessor()
    monkeypatch.setattr(tts, "MOSS_TTS_AVAILABLE", True)
    monkeypatch.setattr(tts, "_moss_tts_model_cache", {})
    monkeypatch.setattr(tts, "_load_moss_tts_engine", lambda name, verbose=False: make_engine(processor))

    assert tts.moss_tts("Hello", "OpenMOSS-Team/MOSS-TTS-v1.5", "xx",
                        str(tmp_path / "out.wav"), verbose=False) is True
    assert "language" not in processor.calls[0]


def test_moss_tts_with_reference_audio(tmp_path, monkeypatch):
    """moss_tts passes a temp WAV reference for voice cloning and cleans it up."""
    processor = FakeProcessor()
    monkeypatch.setattr(tts, "MOSS_TTS_AVAILABLE", True)
    monkeypatch.setattr(tts, "_moss_tts_model_cache", {})
    monkeypatch.setattr(tts, "_load_moss_tts_engine", lambda name, verbose=False: make_engine(processor))

    ref_audio = (np.zeros(16000) * 32767).astype(np.int16)
    result = tts.moss_tts(
        "Hello world",
        "OpenMOSS-Team/MOSS-TTS-v1.5",
        "en",
        str(tmp_path / "output.wav"),
        reference_audio=ref_audio,
        reference_sample_rate=16000,
        verbose=False,
    )

    assert result is True
    assert len(processor.calls) == 1
    reference = processor.calls[0]["reference"]
    assert isinstance(reference, list) and len(reference) == 1
    assert reference[0].endswith(".wav")
    # Reference WAV existed while the message was being built...
    assert processor.reference_existed == [True]
    # ...and is removed after synthesis
    assert not os.path.exists(reference[0])



def test_moss_tts_stereo_output_downmixed_to_mono(tmp_path, monkeypatch):
    """Stereo (channels, samples) decode output is downmixed to a mono WAV."""
    import soundfile as sf

    stereo = np.zeros((2, 24000), dtype=np.float32)
    processor = FakeProcessor(audio=stereo)
    monkeypatch.setattr(tts, "MOSS_TTS_AVAILABLE", True)
    monkeypatch.setattr(tts, "_moss_tts_model_cache", {})
    monkeypatch.setattr(tts, "_load_moss_tts_engine", lambda name, verbose=False: make_engine(processor))

    assert tts.moss_tts("Hello", "OpenMOSS-Team/MOSS-TTS-v1.5", "en",
                        str(tmp_path / "out.wav"), verbose=False) is True
    data, sr = sf.read(str(tmp_path / "out.wav"))
    assert sr == 24000
    assert data.shape == (24000,)


def test_moss_tts_uses_cache(tmp_path, monkeypatch):
    """moss_tts caches the engine so it is only loaded once."""
    load_count = {"count": 0}

    def fake_load_engine(model_name, verbose=False):
        load_count["count"] += 1
        return make_engine()

    monkeypatch.setattr(tts, "MOSS_TTS_AVAILABLE", True)
    monkeypatch.setattr(tts, "_moss_tts_model_cache", {})
    monkeypatch.setattr(tts, "_load_moss_tts_engine", fake_load_engine)

    tts.moss_tts("Hello", "OpenMOSS-Team/MOSS-TTS-v1.5", "en",
                 str(tmp_path / "out1.wav"), verbose=False)
    assert load_count["count"] == 1
    tts.moss_tts("World", "OpenMOSS-Team/MOSS-TTS-v1.5", "en",
                 str(tmp_path / "out2.wav"), verbose=False)
    assert load_count["count"] == 1


def test_moss_tts_default_model_used_when_none(tmp_path, monkeypatch):
    """moss_tts uses _MOSS_TTS_DEFAULT_MODEL when voice_model is None."""
    loaded_models = []

    def fake_load_engine(model_name, verbose=False):
        loaded_models.append(model_name)
        return make_engine()

    monkeypatch.setattr(tts, "MOSS_TTS_AVAILABLE", True)
    monkeypatch.setattr(tts, "_moss_tts_model_cache", {})
    monkeypatch.setattr(tts, "_load_moss_tts_engine", fake_load_engine)

    tts.moss_tts("Hello", None, "en", str(tmp_path / "out.wav"), verbose=False)
    assert loaded_models == [tts._MOSS_TTS_DEFAULT_MODEL]


def test_moss_tts_generate_exception_returns_false(tmp_path, monkeypatch):
    """moss_tts returns False when model.generate raises."""
    class FailingModel(FakeModel):
        def generate(self, **kwargs):
            raise RuntimeError("boom")

    monkeypatch.setattr(tts, "MOSS_TTS_AVAILABLE", True)
    monkeypatch.setattr(tts, "_moss_tts_model_cache", {})
    monkeypatch.setattr(tts, "_load_moss_tts_engine",
                        lambda name, verbose=False: make_engine(model=FailingModel()))

    result = tts.moss_tts("Hello", "OpenMOSS-Team/MOSS-TTS-v1.5", "en",
                          str(tmp_path / "out.wav"), verbose=False)
    assert result is False



# ---------------------------------------------------------------------------
# synthesize_tts_pcm with moss-tts backend
# ---------------------------------------------------------------------------

def _fake_moss_tts_factory(calls):
    import soundfile as sf

    def fake_moss_tts(text, voice_model, output_lang, output_wav,
                      reference_audio=None, reference_sample_rate=16000, verbose=False):
        calls.append({"voice_model": voice_model, "output_lang": output_lang,
                      "reference_audio": reference_audio})
        sf.write(output_wav, np.zeros(24000, dtype=np.float32), 24000)
        return True

    return fake_moss_tts


def test_synthesize_tts_pcm_with_moss_tts_backend(monkeypatch):
    """synthesize_tts_pcm with moss-tts backend returns int16 PCM at target rate."""
    monkeypatch.setattr(tts, "MOSS_TTS_AVAILABLE", True)
    monkeypatch.setattr(tts, "_moss_tts_model_cache", {})
    monkeypatch.setattr(tts, "moss_tts", _fake_moss_tts_factory([]))

    result = tts.synthesize_tts_pcm(
        "Hello world",
        rate=16000,
        output_lang="en",
        voice_backend="moss-tts",
        voice_model="OpenMOSS-Team/MOSS-TTS-v1.5",
        verbose=False,
    )

    assert result is not None
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.int16
    assert len(result) == 16000  # 24kHz output resampled to 16kHz


def test_synthesize_tts_pcm_with_moss_alias_backend(monkeypatch):
    """Legacy backend alias 'moss' maps to the MOSS-TTS synthesis path."""
    calls = []
    monkeypatch.setattr(tts, "MOSS_TTS_AVAILABLE", True)
    monkeypatch.setattr(tts, "_moss_tts_model_cache", {})
    monkeypatch.setattr(tts, "moss_tts", _fake_moss_tts_factory(calls))

    result = tts.synthesize_tts_pcm(
        "Hello world",
        rate=16000,
        output_lang="en",
        voice_backend="moss",
        voice_model="OpenMOSS-Team/MOSS-TTS-v1.5",
        verbose=False,
    )

    assert result is not None
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.int16
    assert len(calls) == 1


def test_synthesize_tts_pcm_moss_tts_replaces_non_moss_model(monkeypatch):
    """synthesize_tts_pcm replaces non-MOSS model names with the default."""
    calls = []
    monkeypatch.setattr(tts, "MOSS_TTS_AVAILABLE", True)
    monkeypatch.setattr(tts, "_moss_tts_model_cache", {})
    monkeypatch.setattr(tts, "moss_tts", _fake_moss_tts_factory(calls))

    tts.synthesize_tts_pcm(
        "Hello world",
        rate=16000,
        output_lang="en",
        voice_backend="moss-tts",
        voice_model="en_US-lessac-medium",  # Piper model – should be replaced
        verbose=False,
    )

    assert len(calls) == 1
    assert calls[0]["voice_model"] == tts._MOSS_TTS_DEFAULT_MODEL


# ---------------------------------------------------------------------------
# synthesize_tts_pcm_with_cloning with moss-tts backend and voice_match
# ---------------------------------------------------------------------------

def test_synthesize_tts_pcm_with_cloning_moss_tts_voice_match(monkeypatch):
    """Voice cloning passes reference audio through to moss_tts."""
    calls = []
    monkeypatch.setattr(tts, "MOSS_TTS_AVAILABLE", True)
    monkeypatch.setattr(tts, "_moss_tts_model_cache", {})
    monkeypatch.setattr(tts, "moss_tts", _fake_moss_tts_factory(calls))

    ref_audio = (np.random.randn(16000) * 32767).astype(np.int16)
    result = tts.synthesize_tts_pcm_with_cloning(
        "Hello world",
        rate=16000,
        output_lang="en",
        reference_audio=ref_audio,
        reference_sample_rate=16000,
        reference_text="This is the reference",
        voice_backend="moss-tts",
        voice_model="OpenMOSS-Team/MOSS-TTS-v1.5",
        voice_match=True,
        verbose=False,
    )

    assert result is not None
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.int16
    assert len(calls) == 1
    assert calls[0]["reference_audio"] is ref_audio


def test_synthesize_tts_pcm_with_cloning_moss_alias_voice_match(monkeypatch):
    """Legacy backend alias 'moss' supports voice cloning via moss_tts."""
    calls = []
    monkeypatch.setattr(tts, "MOSS_TTS_AVAILABLE", True)
    monkeypatch.setattr(tts, "_moss_tts_model_cache", {})
    monkeypatch.setattr(tts, "moss_tts", _fake_moss_tts_factory(calls))

    ref_audio = (np.random.randn(16000) * 32767).astype(np.int16)
    result = tts.synthesize_tts_pcm_with_cloning(
        "Hello world",
        rate=16000,
        output_lang="en",
        reference_audio=ref_audio,
        reference_sample_rate=16000,
        reference_text="This is the reference",
        voice_backend="moss",
        voice_model="OpenMOSS-Team/MOSS-TTS-v1.5",
        voice_match=True,
        verbose=False,
    )

    assert result is not None
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.int16
    assert len(calls) == 1
    assert calls[0]["reference_audio"] is ref_audio


def test_synthesize_tts_pcm_with_cloning_moss_tts_no_voice_match(monkeypatch):
    """Without voice_match, falls through to standard (non-cloning) synthesis."""
    calls = []
    monkeypatch.setattr(tts, "MOSS_TTS_AVAILABLE", True)
    monkeypatch.setattr(tts, "_moss_tts_model_cache", {})
    monkeypatch.setattr(tts, "moss_tts", _fake_moss_tts_factory(calls))

    result = tts.synthesize_tts_pcm_with_cloning(
        "Hello world",
        rate=16000,
        output_lang="en",
        reference_audio=None,
        voice_backend="moss-tts",
        voice_model="OpenMOSS-Team/MOSS-TTS-v1.5",
        voice_match=False,
        verbose=False,
    )

    assert result is not None
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.int16
    assert len(calls) == 1
    assert calls[0]["reference_audio"] is None


def test_synthesize_tts_pcm_with_cloning_moss_tts_end_to_end(monkeypatch):
    """End-to-end: real moss_tts + fake processor/model clone via with_cloning."""
    processor = FakeProcessor()
    monkeypatch.setattr(tts, "MOSS_TTS_AVAILABLE", True)
    monkeypatch.setattr(tts, "_moss_tts_model_cache", {})
    monkeypatch.setattr(tts, "_load_moss_tts_engine", lambda name, verbose=False: make_engine(processor))

    ref_audio = (np.zeros(16000) * 32767).astype(np.int16)
    result = tts.synthesize_tts_pcm_with_cloning(
        "Hello world",
        rate=16000,
        output_lang="fr",
        reference_audio=ref_audio,
        reference_sample_rate=16000,
        voice_backend="moss-tts",
        voice_model="OpenMOSS-Team/MOSS-TTS-v1.5",
        voice_match=True,
        verbose=False,
    )

    assert result is not None
    assert result.dtype == np.int16
    assert processor.calls[0]["language"] == "French"
    assert processor.calls[0]["reference"]


# ---------------------------------------------------------------------------
# Availability flag presence
# ---------------------------------------------------------------------------

def test_moss_tts_availability_flag_exists():
    """MOSS_TTS_AVAILABLE attribute must exist on the tts module."""
    assert hasattr(tts, "MOSS_TTS_AVAILABLE")
    assert isinstance(tts.MOSS_TTS_AVAILABLE, bool)


def test_moss_tts_class_attribute_exists():
    """_MossAutoModel / _MossAutoProcessor must exist on the tts module (may be None)."""
    assert hasattr(tts, "_MossAutoModel")
    assert hasattr(tts, "_MossAutoProcessor")

