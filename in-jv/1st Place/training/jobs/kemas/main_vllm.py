"""Lost in Transcription — Indonesian-Javanese track. Recipe v2 (kerangka; komponen ensembel/editor ditambah hanya bila lulus gerbang bermargin).
VARIAN vLLM (uji kecepatan): satu model Qwen3-ASR-1.7B (assets/model) → backend vLLM 0.23 (qwen_asr.LLM) + beam search 8 lewat LLM.beam_search → PENJAGA LOOP per klip
(run token identik ≥4 atau kata > 4/dtk·durasi+8 → kandidat beam berikutnya; semua gagal → run diringkas) → submission.csv. Tiap klip diproses independen (aturan lomba). TANPA fallback: aset hilang / gagal → berhenti dengan error.
Blok DIAG: statistik agregat keluaran sendiri + metadata (tanpa teks per klip), untuk membandingkan profil tes vs dev dari log eksekusi.
Runtime resmi: Python 3.12, torch 2.11+cu130, transformers 4.57.6, qwen-asr 0.0.6, 1×A100 80GB, ≤2 jam, tanpa jaringan."""
import os; os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")   # vLLM v1 EngineCore: fork gagal bila CUDA sudah diinisialisasi (insiden K2 160001) → spawn + guard __main__
import csv, os, re, sys, time
from pathlib import Path
import numpy as np, torch, librosa, soundfile as sf

ROOT = Path("/code_execution"); DATA = ROOT / "data"; SRC = Path(__file__).resolve().parent
OUT = ROOT / "submission" / "submission.csv"; ASSETS = SRC / "assets"
IS_SMOKE = os.environ.get("LOST_IN_TRANSCRIPTION_IS_SMOKE", "0") == "1"; T0 = time.time()
def log(*a): print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)
MODEL_DIR = Path(os.environ.get("LIT_MODEL_DIR", ASSETS / "model")); LANG = os.environ.get("LIT_LANG", "Indonesian")
BEAMS = int(os.environ.get("LIT_BEAMS", "8"))   # h2_beam 28 Agu: fold B e3 greedy 0,2175 → beam-4 0,1979 → beam-8 0,1952; fold A e1A 0,2081 → 0,1966 → 0,1924; beam-8 vs 4 menang CI kedua fold (jalur resmi qwen_asr 0.0.6 = greedy; num_beams lewat generation_config)
def main():
    assert (MODEL_DIR / "config.json").exists(), f"aset model hilang: {MODEL_DIR}"
    fmt = DATA / "submission_format.csv"; meta = DATA / "test_metadata.csv"
    names = [r["audio_filename"] for r in csv.DictReader(open(fmt if fmt.exists() else meta))]
    log(f"clips: {len(names)} | smoke={IS_SMOKE} | model={MODEL_DIR.name} | lang={LANG} | beams={BEAMS}")
    WAV = SRC / "wav16"; WAV.mkdir(exist_ok=True)
    def wav_path(name):
        p = WAV / (name + ".wav")
        if not p.exists():
            y, _ = librosa.load(str(DATA / "clips" / name), sr=16000, mono=True); sf.write(str(p), y.astype(np.float32), 16000)
        return str(p)
    paths = [wav_path(n) for n in names]; log("audio converted")
    from qwen_asr import Qwen3ASRModel
    from vllm import SamplingParams
    from vllm.sampling_params import BeamSearchParams
    MAXNEW = int(os.environ.get("LIT_MAXNEW", "448")); RUN = int(os.environ.get("LIT_RUN", "6")); CAP = float(os.environ.get("LIT_CAP", "4.0")); B = int(os.environ.get("LIT_CHUNK", "64"))
    t = time.time()
    w = Qwen3ASRModel.LLM(model=str(MODEL_DIR), max_inference_batch_size=B, max_new_tokens=MAXNEW, dtype="bfloat16", gpu_memory_utilization=float(os.environ.get("LIT_GPU_UTIL", "0.85")),
                          max_num_seqs=int(os.environ.get("LIT_MAX_SEQS", "64")), limit_mm_per_prompt={"audio": 1}, seed=0)   # DOKCEK qwen_asr 0.0.6: LLM() mendaftarkan plugin vLLM + SamplingParams greedy; kwargs → vllm.LLM
    log(f"model loaded via vLLM ({time.time()-t:.0f}s)")
    prompt = w._build_text_prompt(context="", force_language=(LANG if LANG and LANG != "None" else None))   # DOKCEK qwen_asr 0.0.6 _infer_asr_vllm: {"prompt", "multi_modal_data": {"audio": [wav]}}
    bp_ = BeamSearchParams(beam_width=BEAMS, max_tokens=MAXNEW, temperature=0.0, length_penalty=1.0) if BEAMS > 1 else None   # DOKCEK vllm 0.23.0 entrypoints/generate/beam_search/offline.py: LLM.beam_search(prompts, params)
    sp_ = SamplingParams(temperature=0.0, max_tokens=MAXNEW)
    log(f"decode: backend=vllm num_beams={BEAMS} chunk={B} max_new={MAXNEW} penjaga run>={RUN} cap={CAP} kata/dtk")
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
    def bersih(t):   # teks beam vLLM = decode(tokens) — bisa memuat prompt (…<asr_text>) & token khusus
        t = t.split("<asr_text>")[-1]
        for tok in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"): t = t.replace(tok, " ")
        return t.replace("\n", " ").strip()
    def jaga(cands, dur):
        cap = CAP * dur + 8
        for k, c in enumerate(cands):
            ws = c.split()
            if maxrun([x.lower() for x in ws]) < RUN and len(ws) <= cap: return c, k
        return " ".join(ringkas(cands[0].split())), -1
    hyps = []; kode = []
    for i in range(0, len(paths), B):
        bp = paths[i:i + B]; inputs = []; durs_b = []
        for p in bp:
            y, sr = sf.read(p, dtype="float32"); assert sr == 16000, p
            if y.ndim > 1: y = y.mean(axis=1)
            inputs.append({"prompt": prompt, "multi_modal_data": {"audio": [y]}}); durs_b.append(len(y) / 16000)
        if BEAMS > 1:
            outs = w.model.beam_search(inputs, bp_, use_tqdm=False)
            cands_all = [[bersih(sq.text) for sq in r.sequences] for r in outs]   # DOKCEK vllm 0.23.0 offline.py:180 → BeamSearchOutput(sequences=[BeamSearchSequence(.text=decode(tokens))])
        else:
            outs = w.model.generate(inputs, sampling_params=sp_, use_tqdm=False)
            cands_all = [[bersih(r.outputs[0].text)] for r in outs]
        assert len(cands_all) == len(bp), (len(cands_all), len(bp))
        for cands, d in zip(cands_all, durs_b):
            h, k = jaga(cands, d); hyps.append(h); kode.append(k)
        log(f"decode {min(i + B, len(paths))}/{len(paths)}")
    log(f"penjaga: kandidat-1 {sum(1 for k in kode if k == 0)} | kandidat lain {sum(1 for k in kode if k > 0)} | diringkas {sum(1 for k in kode if k < 0)}")
    assert len(hyps) == len(names), "jumlah hipotesis != jumlah klip"
    final = [re.sub(r"\s+", " ", h).strip() for h in hyps]
    def diagnostik():
        from collections import Counter; import statistics as st
        lang = {}
        if meta.exists():
            for r in csv.DictReader(open(meta)): lang[r["audio_filename"]] = r.get("language", "?")
        langs = [lang.get(n, "?") for n in names]; log("DIAG lang:", dict(Counter(langs)))
        durs = [sf.info(p).duration for p in paths]
        b = Counter(("<5" if d < 5 else "5-10" if d < 10 else "10-20" if d < 20 else "20-30" if d < 30 else ">=30") for d in durs)
        log(f"DIAG audio: n={len(durs)} total={sum(durs)/3600:.2f}h mean={st.mean(durs):.1f}s min={min(durs):.1f} max={max(durs):.1f} buckets={dict(sorted(b.items()))}")
        vocab = set(l.split("\t")[0] for l in open(SRC / "vocab_latih.tsv", encoding="utf-8")) if (SRC / "vocab_latih.tsv").exists() else set()
        nf = [re.sub(r"[.,?!\"';:]", " ", t).lower().split() for t in final]
        def stats(idx, tag):
            nw = [len(nf[i]) for i in idx]; allw = [w for i in idx for w in nf[i]]; oov = sum(1 for w in allw if w not in vocab) if vocab else -1
            log(f"DIAG[{tag}] n={len(idx)} words/clip={st.mean(nw):.1f} empty={sum(1 for n in nw if n == 0)} oov={oov/max(1,len(allw)):.3f} wps={sum(nw)/max(1e-9, sum(durs[i] for i in idx)):.2f}")
        stats(range(len(names)), "all")
        for L in sorted(set(langs)):
            idx = [i for i, l in enumerate(langs) if l == L]
            if idx: stats(idx, L)
        wl = Counter(min(len(w), 12) for t in nf for w in t); tot = sum(wl.values()); log("DIAG wordlen%:", {k: round(100 * v / tot, 1) for k, v in sorted(wl.items())})
        jv = sum(1 for t in nf for w in t if w in {"ora", "iki", "kui", "kuwi", "opo", "sing", "wis", "wes", "nek", "ono", "ana", "iso", "karo", "aku", "kowe", "dewe", "dhewe", "ngono", "ki"})
        log(f"DIAG jv-marker: {jv/max(1,tot):.4f} per kata")
        JVS = {"ora", "iki", "kui", "kuwi", "opo", "sing", "wis", "wes", "nek", "ono", "ana", "iso", "karo", "aku", "kowe", "dewe", "dhewe", "ngono", "ki"}
        fr = sorted(sum(1 for w in t if w in JVS) / max(1, len(t)) for t in nf); q = lambda p: fr[min(len(fr) - 1, int(p * len(fr)))]
        log(f"DIAG jv-frac per klip: p10={q(.1):.3f} p25={q(.25):.3f} p50={q(.5):.3f} p75={q(.75):.3f} p90={q(.9):.3f} nol={sum(1 for x in fr if x == 0)}")
        wps_all = sorted(len(nf[i]) / max(0.1, durs[i]) for i in range(len(nf))); log(f"DIAG kata/dtk: p50={wps_all[len(wps_all)//2]:.2f} p99={wps_all[int(.99*len(wps_all))]:.2f} maks={wps_all[-1]:.2f}")
    diagnostik()
    def _write(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["audio_filename", "transcript"]); [w.writerow([n, t]) for n, t in zip(names, final)]
        return path
    try: out = _write(OUT)
    except PermissionError: out = _write(SRC / "submission.csv")
    log(f"wrote {len(final)} rows → {out}")

if __name__ == "__main__":
    main()
