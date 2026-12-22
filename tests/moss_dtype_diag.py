"""Diagnostic: load MOSS engine, logging from within python (no PS redirection)."""
import faulthandler
import os
import time
import warnings

LOG = open("moss_dtype_diag2.log", "w", encoding="utf-8", buffering=1)


def log(msg):
    LOG.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
    LOG.flush()
    print(msg, flush=True)


faulthandler.dump_traceback_later(900, exit=True)

log(f"HF_HOME={os.environ.get('HF_HOME')}")
log(f"HF_HUB_OFFLINE={os.environ.get('HF_HUB_OFFLINE')}")

t0 = time.time()
import torch  # noqa: F401
import transformers

log(f"torch {torch.__version__} transformers {transformers.__version__}")
log(f"cuda_available={torch.cuda.is_available()}")

from anytran.tts import _load_moss_tts_engine

t1 = time.time()
log("calling loader...")
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    engine = _load_moss_tts_engine(
        "OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5", verbose=True)
log(f"loader returned: {engine is not None} ({time.time() - t1:.1f}s)")
if engine is not None:
    log(f"DTYPE {next(engine['model'].parameters()).dtype}")
    log(f"DEVICE {engine['device']}")
log(f"warnings caught during load: {len(caught)}")
for w in caught[:20]:
    log(f"  WARN {w.category.__name__}: {str(w.message)[:160]}")
log(f"TOTAL {time.time() - t0:.1f}s")
log("DONE")
faulthandler.cancel_dump_traceback_later()
LOG.close()