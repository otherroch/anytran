# ── VoxCPM 2 (OpenBMM) ─────────────────────────────────────────────────────
try:
    from voxcpm import VoxCPM as _VoxCPM
    VOXCPM_AVAILABLE = True
except Exception:
    _VoxCPM = None
    VOXCPM_AVAILABLE = False

# ── MOSS-TTS ────────────────────────────────────────────────────────────────
try:
    import moss_tts
    MOSS_TTS_AVAILABLE = True
except ImportError:
    moss_tts = None
    MOSS_TTS_AVAILABLE = False
