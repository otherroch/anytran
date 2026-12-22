"""Smoke test: real end-to-end synthesis with --voice-backend moss (plain + cloning)."""
import numpy as np
import soundfile as sf
import sys

from anytran.tts import synthesize_tts_pcm, synthesize_tts_pcm_with_cloning, MOSS_TTS_AVAILABLE

print("MOSS_TTS_AVAILABLE:", MOSS_TTS_AVAILABLE)
if not MOSS_TTS_AVAILABLE:
    print("SKIP: torch/transformers not installed")
    sys.exit(0)

text = "Hello, this is a test of the MOSS text to speech system."

# 1) Plain synthesis (no cloning)
pcm = synthesize_tts_pcm(text, rate=24000, output_lang="en", voice_backend="moss", verbose=True)
print("plain result type:", type(pcm))
if pcm is not None and len(pcm) > 0:
    arr = np.asarray(pcm)
    print("plain shape:", arr.shape, "dtype:", arr.dtype)
    sf.write("moss_plain_test.wav", arr, 24000)
    print("WROTE moss_plain_test.wav")
else:
    print("FAIL: plain synthesis returned empty")

# 2) Voice cloning using the plain output as reference audio
if pcm is not None and len(pcm) > 0:
    arr = np.asarray(pcm)
    if arr.ndim == 2:  # stereo -> mono
        arr = arr.mean(axis=1)
    ref = (arr.astype(np.float32) if arr.dtype != np.float32 else arr)
    if np.max(np.abs(ref)) > 1.0:
        ref = ref / 32768.0
    pcm2 = synthesize_tts_pcm_with_cloning(
        text, rate=24000, output_lang="en",
        reference_audio=ref, reference_sample_rate=24000,
        voice_backend="moss", voice_match=True, verbose=True,
    )
    print("cloning result type:", type(pcm2))
    if pcm2 is not None and len(pcm2) > 0:
        arr2 = np.asarray(pcm2)
        print("cloning shape:", arr2.shape, "dtype:", arr2.dtype)
        sf.write("moss_clone_test.wav", arr2, 24000)
        print("WROTE moss_clone_test.wav")
    else:
        print("FAIL: cloning synthesis returned empty")

print("DONE")