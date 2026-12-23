# TTS (Text-to-Speech) Backends

This document describes all available TTS backends for voice synthesis in anytran.

Voice output is produced in **Stage 3** when `--scribe-voice` or `--slate-voice` is specified.  
The backend is selected with `--voice-backend` (`moss` is accepted as a
legacy alias for `moss-tts`).

---

## Backend Summary

| Backend    | Type              | Offline | Voice Cloning | Install                          |
|------------|-------------------|---------|---------------|----------------------------------|
| `auto`     | auto-select       | ✓ (if Piper available) | –    | –                                |
| `gtts`     | Cloud             | ✗       | ✗             | included (base install)          |
| `piper`    | Local neural      | ✓       | ✗             | `pip install -e .[piper]`        |
| `custom`   | Local neural (Qwen3-TTS) | ✓ | ✓ (Base model) | `pip install -e .[custom]` |
| `fish`     | Local neural (fish-speech) | ✓ | ✓          | `pip install -e .[fish]`         |
| `indextts` | Local neural (IndexTTS)    | ✓ | ✓          | see [IndexTTS install](#indextts-indexteamindextts-2) |
| `coqui`    | Local neural (coqui-tts XTTS v2) | ✓ | ✓     | `pip install -e .[coqui]`        |
| `voxcpm`   | Local neural (VoxCPM 2)           | ✓ | ✓     | `pip install "anytran[voxcpm]"`  |
| `moss-tts` | Local neural (MOSS-TTS v1.5)      | ✓ | ✓     | `pip install "anytran[moss-tts]"` |

---

## `auto` (default)

**Default behavior**: prefers Piper TTS if installed, otherwise falls back to gTTS automatically.

```bash
anytran --input sample.wav --output-lang fr --slate-voice output.wav
# --voice-backend auto is the default; no flag required
```

---

## `gtts` — Google Text-to-Speech

Cloud-based TTS provided by Google. No installation is required beyond the base anytran install.

- **Requires**: Internet connection
- **Languages**: Wide language support
- **Voice cloning**: Not supported

```bash
anytran --input sample.wav --output-lang fr --slate-voice output.wav --voice-backend gtts
```

---

## `piper` — Local Piper TTS

Fast, offline neural TTS with a large selection of voices and languages.

- **Install**: `pip install -e .[piper]`
- **Offline**: Yes
- **Voice cloning**: Not supported (fixed voices only)
- **Fallback**: Automatically falls back to gTTS if Piper is not installed

### Selecting a voice

Use `--voice-model` with a Piper voice name in `{language_code}-{speaker_name}-{quality}` format:

```bash
anytran --input sample.wav --output-lang fr --slate-voice output.wav \
  --voice-backend piper --voice-model fr_FR-siwis-medium
```

Common voices:
- `en_US-lessac-medium` — English (US), clear male voice (default)
- `en_US-norman-medium` — English (US), alternative speaker
- `en_GB-amy-medium` — English (British)
- `es_ES-carla-x-low` — Spanish
- `fr_FR-siwis-medium` — French

See the [Piper voice list](https://github.com/rhasspy/piper/blob/master/VOICES.md) for all available voices.

### Auto voice matching

Use `--voice-match` to automatically select the best Piper voice for the input speaker:

```bash
anytran --input sample.wav --output-lang fr --slate-voice output.wav \
  --voice-backend piper --voice-match
```

See [VOICE_MATCHING.md](VOICE_MATCHING.md) for details.

---

## `custom` — Qwen3-TTS

Local neural TTS based on Alibaba's [Qwen3-TTS](https://huggingface.co/Qwen) models.  
Supports both a built-in speaker (CustomVoice) and zero-shot voice cloning (Base).

- **Install**: `pip install -e .[custom]`
- **Offline**: Yes (after initial model download from HuggingFace)
- **GPU recommended**: Yes (`device_map="auto"` will use GPU if available)

### Models

| Model | Description |
|-------|-------------|
| `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` | Default. Uses built-in "Ryan" speaker. |
| `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | Enables voice cloning with reference audio. |

Specify the model with `--voice-model`:

```bash
# Default CustomVoice model (built-in speaker)
anytran --input sample.wav --output-lang fr --slate-voice output.wav \
  --voice-backend custom

# Base model with voice cloning via --voice-match
anytran --input sample.wav --output-lang fr --slate-voice output.wav \
  --voice-backend custom \
  --voice-model Qwen/Qwen3-TTS-12Hz-1.7B-Base \
  --voice-match
```

### Language support

Qwen3-TTS supports many languages including English (`en`), Chinese (`zh-CN`, `zh-TW`), French (`fr`), Spanish (`es`), German (`de`), Japanese (`ja`), Korean (`ko`), and more. The `--output-lang` value is automatically mapped to the correct language name.

---

## `fish` — fish-speech

Local neural TTS based on [fish-speech](https://github.com/fishaudio/fish-speech) by fishaudio.  
Supports zero-shot voice cloning with a reference audio clip and its transcript.

- **Install**: `pip install -e .[fish]`
- **Offline**: Yes (after initial model download from HuggingFace)
- **GPU recommended**: Yes

### Models

| Model | Description |
|-------|-------------|
| `fishaudio/s1-mini` or `fishaudio/openaudio-s1-mini` | Default. Compact, fast. |
| `fishaudio/fish-speech-1.5` | Alternative model. |

```bash
# Default model
anytran --input sample.wav --output-lang fr --slate-voice output.wav \
  --voice-backend fish

# Specific model
anytran --input sample.wav --output-lang fr --slate-voice output.wav \
  --voice-backend fish --voice-model fishaudio/fish-speech-1.5
```

### Voice cloning

When `--voice-match` is enabled, anytran automatically supplies a reference audio clip from the input stream to fish-speech for voice cloning:

```bash
anytran --input sample.wav --output-lang fr --slate-voice output.wav \
  --voice-backend fish --voice-match
```

The reference audio is resampled to 44.1 kHz (as required by fish-speech) before being passed to the model.

---

## `indextts` — IndexTTS

Local neural TTS based on [IndexTTS](https://github.com/index-tts/index-tts) (IndexTeam/IndexTTS-2).  
Designed for high-quality voice cloning from a short speaker prompt.

### Installation

IndexTTS is not published on PyPI. Install it manually first, then install the anytran extra:

```bash
GIT_LFS_SKIP_SMUDGE=1 pip install git+https://github.com/index-tts/index-tts.git
pip install "anytran[index-tts]"
```

> The `GIT_LFS_SKIP_SMUDGE=1` flag skips large example audio files tracked by Git LFS — these are not needed at runtime.

### Models

| Model | Description |
|-------|-------------|
| `IndexTeam/IndexTTS-2` | Default. Downloaded automatically via HuggingFace Hub. |

```bash
anytran --input sample.wav --output-lang fr --slate-voice output.wav \
  --voice-backend indextts
```

### Voice cloning

IndexTTS clones the speaker's voice from a reference audio prompt.  
Use `--voice-match` to automatically supply a speaker prompt from the input stream:

```bash
anytran --input sample.wav --output-lang fr --slate-voice output.wav \
  --voice-backend indextts --voice-match
```

Without `--voice-match`, anytran will attempt synthesis without a reference prompt. Most IndexTTS deployments require a prompt, so synthesis may fail in that case.

---

## `coqui` — coqui-tts (XTTS v2)

Local neural TTS based on [coqui-tts](https://pypi.org/project/coqui-tts/), the Python 3.12-compatible
maintained fork of the original coqui-ai/TTS library.  
Uses the XTTS v2 model for high-quality, multilingual speech synthesis with zero-shot voice cloning.

- **Install**: `pip install "anytran[coqui]"`
- **Offline**: Yes (after initial model download)
- **Python 3.12**: ✓ fully supported (uses `coqui-tts`, not the unmaintained `TTS` package)
- **GPU recommended**: Yes (CUDA auto-detected; falls back to CPU)

> **Note on the original coqui-ai/TTS**: The original package (`pip install TTS`) does not support
> Python 3.12 — it raises `RuntimeError: TTS requires python >= 3.9 and < 3.12`. The `coqui-tts`
> fork fixes this and is API-compatible.

### Models

| Model | Description |
|-------|-------------|
| `tts_models/multilingual/multi-dataset/xtts_v2` | Default. 17 languages, zero-shot voice cloning. |

XTTS v2 supports 17 languages: `en`, `es`, `fr`, `de`, `it`, `pt`, `pl`, `tr`, `ru`, `nl`, `cs`,
`ar`, `zh-cn`, `hu`, `ko`, `ja`, `hi`.

### Basic usage

```bash
# Synthesize in French (no voice cloning)
anytran --input sample.wav --output-lang fr --slate-voice output.wav \
  --voice-backend coqui
```

### Voice cloning with --voice-match

When `--voice-match` is enabled, anytran passes a reference audio clip from the input stream
to XTTS v2 for zero-shot voice cloning.  The synthesized speech will closely match the
speaker's voice:

```bash
anytran --input sample.wav --output-lang fr --slate-voice output.wav \
  --voice-backend coqui --voice-match
```

### Specifying a model

Use `--voice-model` to override the default XTTS v2 model with any coqui-tts model identifier:

```bash
anytran --input sample.wav --output-lang fr --slate-voice output.wav \
  --voice-backend coqui \
  --voice-model tts_models/multilingual/multi-dataset/xtts_v2
```

---

## `voxcpm` — VoxCPM 2 (OpenBMB)

Local neural TTS based on [VoxCPM 2](https://huggingface.co/openbmb/VoxCPM2) by OpenBMB.  
A 2B-parameter, tokenizer-free TTS model supporting 30 languages with zero-shot voice cloning.

- **Install**: `pip install "anytran[voxcpm]"`
- **Offline**: Yes (after initial model download from HuggingFace)
- **Python**: ≥ 3.10, < 3.13 (requires Torch ≥ 2.5)
- **Output sample rate**: 48 kHz (resampled to the configured `--rate` automatically)
- **GPU recommended**: Yes

### Models

| Model | Description |
|-------|-------------|
| `openbmb/VoxCPM2` | Default. 2B parameters, 30 languages, zero-shot voice cloning. |

Language is inferred automatically from the input text — no language flag is required.

### Basic usage

```bash
# Synthesize without voice cloning
anytran --input sample.wav --output-lang fr --slate-voice output.wav \
  --voice-backend voxcpm
```

### Voice cloning with --voice-match

When `--voice-match` is enabled, anytran passes a reference audio clip from the input
stream to VoxCPM for zero-shot voice cloning:

```bash
anytran --input sample.wav --output-lang fr --slate-voice output.wav \
  --voice-backend voxcpm --voice-match
```

By default, VoxCPM reuses one reference clip across windows/chunks for stable
voice identity. Use `--no-consistent-voice-clone` to use per-window reference
audio instead.

### Specifying a model

Use `--voice-model` to override the default model with any HuggingFace repo id:

```bash
anytran --input sample.wav --output-lang fr --slate-voice output.wav \
  --voice-backend voxcpm --voice-model openbmb/VoxCPM2
```

---

## `moss-tts` — MOSS-TTS v1.5 (OpenMOSS, alias: `moss`)

Local neural TTS based on [MOSS-TTS v1.5](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-v1.5)
by OpenMOSS. An 8B-parameter `MossTTSDelay` model supporting 31 languages
with zero-shot voice cloning. Loaded from HuggingFace via
`AutoModel`/`AutoProcessor` with `trust_remote_code=True` (upstream:
<https://github.com/OpenMOSS/MOSS-TTS>).

- **Install**: `pip install "anytran[moss-tts]"` (torch + torchaudio +
  transformers; upstream pins torch==2.9.1+cu128 / transformers==5.0.0 —
  for CUDA, follow the upstream `torch-runtime` profile in a dedicated venv)
- **Offline**: Yes (after initial model download from HuggingFace)
- **Python**: ≥ 3.10
- **Output sample rate**: 24 kHz (resampled to the configured `--rate` automatically)
- **GPU recommended**: Yes (8B model; CPU works but is slow)

### Models

| Model | Description |
|-------|-------------|
| `OpenMOSS-Team/MOSS-TTS-v1.5` | Default. 8B `MossTTSDelay`, 31 languages, zero-shot voice cloning, 24 kHz mono. |
| `OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5` | 4B `MossTTSLocal`, 48 kHz stereo output (downmixed to mono by anytran). |
| `OpenMOSS-Team/MOSS-TTS` | MOSS-TTS 1.0, 8B `MossTTSDelay`, 20 languages. |

The output language is passed as a language tag (e.g. `--output-lang fr`
becomes `language="French"`); unknown language codes omit the tag and the
model infers the language from the text.

### Basic usage

```bash
# Synthesize without voice cloning
anytran --input sample.wav --output-lang fr --slate-voice output.wav \
  --voice-backend moss-tts
```

### Voice cloning with --voice-match

When `--voice-match` is enabled, anytran passes a reference audio clip from the input
stream to MOSS-TTS for zero-shot voice cloning:

```bash
anytran --input sample.wav --output-lang fr --slate-voice output.wav \
  --voice-backend moss-tts --voice-match
```

By default, MOSS-TTS reuses one reference clip across windows/chunks for
stable voice identity. Use `--no-consistent-voice-clone` to use per-window
reference audio instead.

### Specifying a model

Use `--voice-model` to override the default model with any MOSS-TTS HuggingFace repo id:

```bash
anytran --input sample.wav --output-lang fr --slate-voice output.wav \
  --voice-backend moss-tts --voice-model OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5
```

---

## Comparing backends

| Feature | gtts | piper | custom | fish | indextts | coqui | voxcpm | moss-tts |
|---------|------|-------|--------|------|----------|-------|--------|
| Internet required | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Voice cloning | ✗ | ✗ | ✓ (Base) | ✓ | ✓ | ✓ | ✓ | ✓ |
| GPU needed | ✗ | ✗ | recommended | recommended | recommended | recommended | recommended | recommended |
| Language breadth | wide | wide | wide | wide | wide | 17 languages | 30 languages | 31 languages |
| Naturalness | medium | good | excellent | excellent | excellent | excellent | excellent |
| Speed (CPU) | fast (cloud) | fast | slow | slow | slow | slow | slow | slow |
| Python 3.12 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ (needs <3.13) | ✓ (needs >=3.10) |

---

## See also

- [Voice Matching](VOICE_MATCHING.md) — auto-matching voice features for Piper, custom (Base model), fish, IndexTTS, coqui, VoxCPM, and MOSS-TTS
- [Command Line Options Reference](OPTIONS.md) — full reference for `--voice-backend`, `--voice-model`, `--voice-lang`, and `--voice-match`
- [Installation](INSTALLATION.md) — GPU support and per-feature install commands

