"""Lost in Transcription — Indonesian-Javanese track. Recipe v11 (13 Sep 2026, DRAFT — BELUM DIUJI di runtime resmi):
Qwen3-Omni-30B-A3B-Instruct thinker hasil SFT LoRA (adapter digabung → assets/model, layout penuh kunci thinker.*) didekode GREEDY lewat vLLM 0.23
(versi yang ADA di runtime juri) + segmentasi ≤28 dtk + penjaga loop + K3 + K4. Tiap klip diproses independen (aturan lomba); tanpa fallback;
TANPA DIAGNOSTIK test set. Prompt = varian 'jvid' (sistem + instruksi campur kode) yang dipakai saat SFT & eval (zero-shot 0,2182 vs resmi 0,2404).
Runtime resmi: Python 3.12, torch 2.11+cu130, vllm 0.23.0, transformers 4.57.6, 1×A100 80GB, ≤2 jam, tanpa jaringan.
DOKCEK (13 Sep): uji_omni_vllm.py (LLM(..., limit_mm_per_prompt={'audio':1}, skip_mm_profiling=True) — bug cu_seqlens vLLM 0.23; prompt = chat template
HF + multi_modal_data {'audio': [(y,16000)]}); memori zip-30b-vllm-jit-maxjobs: MAX_JOBS kecil + FLASHINFER_NVCC_THREADS=1 SEBELUM import vllm (JIT
FlashInfer bila kernel prebuilt tak ada; 1310vl OOM host 30 cicc); waktu: LLM() pertama 751 dtk (JIT) di H200, dekode 0,15 dtk/klip → 2.118 klip ≈ 25 mnt.
main.py v10 (k3/k4/segmen/jaga disalin utuh; pemilih kesepakatan & aset Whisper/W1 TIDAK dipakai di v11)."""
import csv, os, re, sys, time
from pathlib import Path
# --- WAJIB sebelum import vllm/torch: pagar JIT FlashInfer (memori zip-30b-vllm-jit-maxjobs) ---
os.environ.setdefault("MAX_JOBS", "4"); os.environ.setdefault("FLASHINFER_NVCC_THREADS", "1"); os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np, torch, librosa, soundfile as sf
import logging as _lg
_lg.disable(_lg.WARNING)   # higiene log juri (500 baris, dipotong dari depan) — lihat main.py v10

ROOT = Path("/code_execution"); DATA = ROOT / "data"; SRC = Path(__file__).resolve().parent
OUT = ROOT / "submission" / "submission.csv"; ASSETS = SRC / "assets"
IS_SMOKE = os.environ.get("LOST_IN_TRANSCRIPTION_IS_SMOKE", "0") == "1"; T0 = time.time()
def log(*a): print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)
MODEL_DIR = Path(os.environ.get("LIT_MODEL_DIR", ASSETS / "model"))
MAXSEQ = int(os.environ.get("LIT_MAXSEQ", "8")); CHUNK = int(os.environ.get("LIT_CHUNK", "64")); MAXNEW = int(os.environ.get("LIT_MAXNEW", "448"))
GPU_UTIL = float(os.environ.get("LIT_GPU_UTIL", "0.90")); MAXLEN = int(os.environ.get("LIT_MAXLEN", "8192"))
RUN = int(os.environ.get("LIT_RUN", "6")); CAP = float(os.environ.get("LIT_CAP", "4.0")); SEGMEN = float(os.environ.get("LIT_SEGMEN", "28"))
SYSMSG = "You are a speech recognition system."
INSTR = ("Transcribe this speech exactly as spoken. The speakers mix Indonesian and Javanese; keep every word in the "
         "language it was spoken and do not translate. Output only the transcript, nothing else.")
assert (MODEL_DIR / "config.json").exists(), f"aset model hilang: {MODEL_DIR}"   # TANPA fallback
fmt = DATA / "submission_format.csv"; meta = DATA / "test_metadata.csv"
names = [r["audio_filename"] for r in csv.DictReader(open(fmt if fmt.exists() else meta))]
# 14 Sep 22:10 k1 1800k1 FAIL: torch.cuda.is_available() di sini menyentuh CUDA SEBELUM vLLM mem-fork EngineCore →
# "Cannot re-initialize CUDA in forked subprocess". uji_omni_vllm.py (lulus di ev) tak pernah menyentuh torch.cuda. JANGAN sentuh torch.cuda sebelum LLM().
log(f"clips: {len(names)} | smoke={IS_SMOKE} | gpu_env={os.environ.get('NVIDIA_VISIBLE_DEVICES', '?')} | model={MODEL_DIR.name} | maxseq={MAXSEQ} chunk={CHUNK}")
WAV = SRC / "wav16"; WAV.mkdir(exist_ok=True)
def wav_path(name):
    p = WAV / (name + ".wav")
    if not p.exists():
        y, _ = librosa.load(str(DATA / "clips" / name), sr=16000, mono=True); sf.write(str(p), y.astype(np.float32), 16000)
    return str(p)
paths = [wav_path(n) for n in names]; log("audio converted")
sys.path.insert(0, str(SRC)); from lib_segmen import segmen as potong
def segmen_klip(p):
    y, sr = sf.read(p, dtype="float32"); assert sr == 16000, p
    if y.ndim > 1: y = y.mean(axis=1)
    return (potong(y, sr, maks=SEGMEN) if SEGMEN > 0 else [y])
UNIT = [(ci, s) for ci, p in enumerate(paths) for s in segmen_klip(p)]   # (klip, audio) per unit; urutan deterministik
log(f"units: {len(UNIT)} dari {len(paths)} klip (segmen ≤{SEGMEN}s)")

# --- penjaga loop (main.py v10, greedy = 1 kandidat) ---
def maxrun(ws):
    b = c = 1
    for x, y in zip(ws, ws[1:]): c = c + 1 if x == y else 1; b = max(b, c)
    return b
def ringkas(ws):
    out = []
    for x in ws:
        if len(out) >= RUN - 1 and all(o == x for o in out[-(RUN - 1):]): continue
        out.append(x)
    return out
def jaga1(c, dur):
    ws = c.split()
    if maxrun([x.lower() for x in ws]) < RUN and len(ws) <= CAP * dur + 8: return c, 0
    return " ".join(ringkas(ws)), -1
# --- K3 / K4 (disalin utuh dari main.py v10) ---
_SATUAN = ["nol", "satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "delapan", "sembilan"]
def _angka2kata(n):
    if n < 10: return _SATUAN[n]
    if n < 20: return "sepuluh" if n == 10 else ("sebelas" if n == 11 else _SATUAN[n - 10] + " belas")
    if n < 100: p, s = divmod(n, 10); return _SATUAN[p] + " puluh" + (f" {_angka2kata(s)}" if s else "")
    if n < 200: s = n - 100; return "seratus" + (f" {_angka2kata(s)}" if s else "")
    if n < 1000: p, s = divmod(n, 100); return _SATUAN[p] + " ratus" + (f" {_angka2kata(s)}" if s else "")
    if n < 2000: s = n - 1000; return "seribu" + (f" {_angka2kata(s)}" if s else "")
    if n < 1000000: p, s = divmod(n, 1000); return _angka2kata(p) + " ribu" + (f" {_angka2kata(s)}" if s else "")
    return str(n)
_FILLER = {"e", "em", "mm", "hmm"}
def k3(raw):
    out = []
    for t in raw.split():
        low = t.lower(); inti = low.rstrip(",.!?;:") if "..." not in low else low
        if inti in _FILLER and "..." not in low: continue
        if inti == "a...": continue
        pol = low.strip(",.!?;:") if "..." not in low else low
        if re.fullmatch(r"\d+", pol) and int(pol) < 1000000: out.extend(_angka2kata(int(pol)).split()); continue
        m = re.fullmatch(r"(\d+)-(\d+)", pol)
        if m and int(m.group(1)) < 1000000 and int(m.group(2)) < 1000000:
            out.extend((_angka2kata(int(m.group(1))) + " sampai " + _angka2kata(int(m.group(2)))).split()); continue
        out.append(t)
    return " ".join(out)
def _polos(w): return re.sub(r"[^\w']", "", w.replace("...", "")).lower()
def k4(raw):
    ws = [(w.replace("...", "") if w.endswith("...") and _polos(w) not in _FILLER and _polos(w) else w) for w in raw.split()]
    out = [w for w in ws if _polos(w) not in _FILLER]
    return " ".join(out) if out else raw

# ===== vLLM (jalur uji_omni_vllm.py, DOKCEK di kepala) =====
from transformers import AutoProcessor
from vllm import LLM, SamplingParams
proc = AutoProcessor.from_pretrained(str(MODEL_DIR))
conv = [{"role": "system", "content": [{"type": "text", "text": SYSMSG}]},
        {"role": "user", "content": [{"type": "audio", "audio": "x.wav"}, {"type": "text", "text": INSTR}]}]
PROMPT = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
t = time.time()
llm = LLM(model=str(MODEL_DIR), dtype="bfloat16", max_model_len=MAXLEN, max_num_seqs=MAXSEQ, limit_mm_per_prompt={"audio": 1},
          gpu_memory_utilization=GPU_UTIL, seed=0, skip_mm_profiling=True)
log(f"vLLM siap ({time.time()-t:.0f}s)")
sp = SamplingParams(temperature=0.0, max_tokens=MAXNEW)
teks = [[] for _ in paths]; kode = [0] * len(paths); n_ringkas = 0
for i0 in range(0, len(UNIT), CHUNK):
    blok = UNIT[i0:i0 + CHUNK]
    outs = llm.generate([{"prompt": PROMPT, "multi_modal_data": {"audio": [(y, 16000)]}} for _, y in blok], sampling_params=sp, use_tqdm=False)
    for (ci, y), o in zip(blok, outs):
        h, k = jaga1(o.outputs[0].text.replace("\n", " ").strip(), len(y) / 16000)
        teks[ci].append(h); n_ringkas += (k < 0)
    log(f"decode {min(i0 + CHUNK, len(UNIT))}/{len(UNIT)} unit")
hyps = [" ".join(t for t in teks[ci] if t).strip() for ci in range(len(paths))]
assert len(hyps) == len(names), "jumlah hipotesis != jumlah klip"
log(f"penjaga: diringkas {n_ringkas}/{len(UNIT)} unit")
hyps = [k3(h) for h in hyps]; hyps = [k4(h) for h in hyps]
final = [re.sub(r"\s+", " ", h).strip() for h in hyps]
def _write(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["audio_filename", "transcript"]); [w.writerow([n, t]) for n, t in zip(names, final)]
    return path
try: out = _write(OUT)
except PermissionError: out = _write(SRC / "submission.csv")
log(f"wrote {len(final)} rows → {out}")
