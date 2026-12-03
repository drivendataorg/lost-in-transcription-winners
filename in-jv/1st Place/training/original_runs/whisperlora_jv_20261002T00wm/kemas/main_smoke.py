"""[SMOKE / PIPELINE-ONLY BUILD v2 — tanpa aset model; dikemas TERPISAH sebagai submission_v2_pipe.zip untuk slot smoke test panitia (batas 60 dtk).]
Membuktikan runtime ujung-ke-ujung: pustaka (torch, transformers, qwen_asr), GPU, dekode audio, tulis CSV. Keluaran = placeholder tetap, BUKAN prediksi.
Zip submisi sebenarnya (submission_v2.zip) memakai main.py yang memuat model; keduanya tidak pernah dicampur (tanpa fallback)."""
import csv, os, time
from pathlib import Path
import numpy as np, torch, librosa, soundfile as sf
ROOT = Path("/code_execution"); DATA = ROOT / "data"; SRC = Path(__file__).resolve().parent; OUT = ROOT / "submission" / "submission.csv"; T0 = time.time()
def log(*a): print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)
fmt = DATA / "submission_format.csv"; meta = DATA / "test_metadata.csv"
names = [r["audio_filename"] for r in csv.DictReader(open(fmt if fmt.exists() else meta))]
log(f"PIPELINE-ONLY smoke build | clips: {len(names)} | smoke={os.environ.get('LOST_IN_TRANSCRIPTION_IS_SMOKE')} | cuda={torch.cuda.is_available()}")
import qwen_asr, transformers; log(f"libs ok: torch {torch.__version__} | transformers {transformers.__version__} | qwen_asr {getattr(qwen_asr, '__version__', '?')}")
if torch.cuda.is_available(): log("gpu:", torch.cuda.get_device_name(0))
WAV = SRC / "wav16"; WAV.mkdir(exist_ok=True); durs = []
for n in names[:20]:
    y, _ = librosa.load(str(DATA / "clips" / n), sr=16000, mono=True); p = WAV / (n + ".wav"); sf.write(str(p), y.astype(np.float32), 16000); durs.append(sf.info(str(p)).duration)
log(f"audio: n={len(durs)} min={min(durs):.1f}s max={max(durs):.1f}s")
final = ["tes"] * len(names); log("PIPELINE-ONLY MODE: placeholder transcripts")
def _write(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["audio_filename", "transcript"]); [w.writerow([n, t]) for n, t in zip(names, final)]
    return path
try: out = _write(OUT)
except PermissionError: out = _write(SRC / "submission.csv")
log(f"wrote {len(final)} rows → {out}")
