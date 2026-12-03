"""[main_kolam3b, 26 Sep 2026] KOLAM BENIH pra-registrasi (RENCANA-V2 00:06): inti B g+5 ∪ D g+5 ∪ E g+5 (resep sama, beda benih), P_Q 0,31 (= paket terkirim, tidak dikisi).
Vonis 20260926T08vE: non-id −0,325 vs inti B, P 0,963, C2 −0,06 · C5 −0,40 → LULUS gerbang kirim. Selain bawaan P_Q = main_kolam3.py PERSIS.
[asal main_kolam3, 25 Sep 2026] kolam 3 inti (B g+5 ∪ v13 g+5 ∪ C g+5), P_Q 0,25 — pemenang kisi3; selain 2 bawaan ini = main_kolam.py.
Lost in Transcription — Indonesian-Javanese track. Recipe v13 (15 Sep 2026): MBR + ROVER tingkat-kata atas Omni (greedy+sampel) + BEBERAPA model Qwen3-ASR (greedy, 1 kandidat/model).
Kandidat per unit audio (klip dipotong ≤28 dtk di jeda sunyi, deterministik): (A) Qwen3-Omni-30B-A3B thinker LoRA-merge (assets/model) lewat vLLM 0.23:
1 greedy + NSAMP sampel (T=0,7); (B) Qwen3-ASR-1.7B SFT (assets/model_qwen, = model v10) beam-QBEAMS, QTOPK kandidat teratas (bobot W). Pilihan = kandidat dgn rerata
jarak edit kata terkecil ke kandidat lain (MBR/konsensus), lalu penjaga loop + K3 + K4 (disalin dari main.py v10). Tiap klip independen (aturan lomba); tanpa fallback;
TANPA diagnostik test set. Dev bersih 372 (CV 2-fold, 15 Sep): 0,1597–0,1618 vs v10 0,1665–0,1672.
STRUKTUR: proses utama TIDAK menyentuh CUDA; tahap A dan B dijalankan sebagai SUBPROSES terpisah (python main.py --stage omni|qwen) supaya vLLM (fork EngineCore) dan
transformers tidak berebut CUDA (insiden k1 14 Sep: "Cannot re-initialize CUDA in forked subprocess"). Hasil tahap ditulis JSON di SRC/tahap_*.json (resume bila ada).
Runtime resmi: Python 3.12, torch 2.11+cu130, vllm 0.23.0, transformers 4.57.6, qwen-asr 0.0.6, 1×A100 80GB, ≤2 jam, tanpa jaringan.
DOKCEK: main_omni.py (vLLM: limit_mm_per_prompt audio 1, skip_mm_profiling, MAX_JOBS pagar JIT; lulus k1 1800k1), main.py v10 fase A (beam Qwen, lp 1,2, lulus k1
1000k1), uji_omni_vllm.py --n_samp (SamplingParams n/temperature/seed; dump 1600nb/1640nb/1715nb), 70_mbr_cv.py (MBR)."""
import csv, json, os, re, sys, time
from pathlib import Path
os.environ.setdefault("MAX_JOBS", "4"); os.environ.setdefault("FLASHINFER_NVCC_THREADS", "1"); os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import logging as _lg
_lg.disable(_lg.WARNING)
ROOT = Path("/code_execution"); DATA = ROOT / "data"; SRC = Path(__file__).resolve().parent
OUT = ROOT / "submission" / "submission.csv"; ASSETS = SRC / "assets"
IS_SMOKE = os.environ.get("LOST_IN_TRANSCRIPTION_IS_SMOKE", "0") == "1"; T0 = time.time()
def log(*a): print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)
M_OMNI = Path(os.environ.get("LIT_MODEL_OMNI", ASSETS / "model"))
# KOLAM (24 Sep 2026, vB8 lulus evaluator 97: vs inti B −0,13, kedua fold negatif): beberapa model Omni dijalankan BERURUTAN (subproses terpisah →
# GPU bersih antar model); kandidat per unit = [g model-0] + s model-0 + [g model-1] + s model-1 (sama persis dgn 113_kisi_kolam.py). Format "dir:NSAMP,…".
OMNI = [(ASSETS / d.split(":")[0], int(d.split(":")[1])) for d in os.environ.get("LIT_OMNI", "model:5,model_b:5,model_c:5").split(",") if d]   # = layout zip v11 (assets/model = Omni gabungan s2); Qwen v10 ditambahkan sbg assets/model_qwen
M_QWEN = Path(os.environ.get("LIT_MODEL_QWEN", ASSETS / "model_qwen"))
# v13 (15 Sep 21:30): kandidat Qwen = GREEDY dari beberapa model yang dilatih BERBEDA (keragaman model > kedalaman beam; dev: v10+podcast greedy 0,1558 vs beam-16 1 model 0,1573)
QMODELS = [ASSETS / d for d in os.environ.get("LIT_QMODELS", "model_qwen,model_qwen_pod").split(",") if d]
NSAMP = int(os.environ.get("LIT_NSAMP", "16")); TEMP = float(os.environ.get("LIT_TEMP", "0.7")); SEED_SAMP = int(os.environ.get("LIT_SEED", "14"))
# PORSI SUARA Qwen P_Q tetap (73_mbr_porsi + 72_ketahanan, 15 Sep): bobot kandidat Qwen = P_Q/(1−P_Q)·(jumlah kandidat Omni)/(jumlah kandidat Qwen).
# Bobot TETAP w=2 terbukti rapuh (N16 −0,75 tapi N8 +0,10/+0,18 vs v10); porsi 0,31 stabil lintas N 4–24 dan 2 benih (N8 0,1618/0,1628 · N16 0,1605 · N24 0,1605).
# 25 Sep vBC5: P_Q 0,25 = pemenang kisi3 (20260925T17k3, non-id 0,21538; aturan ≥0,10 vs 0,2) — juga lebih dekat ke 0,31 yg tervalidasi stabil
QBEAMS = int(os.environ.get("LIT_QBEAMS", "1")); QTOPK = int(os.environ.get("LIT_QTOPK", "1")); P_Q = float(os.environ.get("LIT_PQ", "0.31")); LP = float(os.environ.get("LIT_LP", "1.2"))
# 25 Sep (keputusan user "ok kita pakai no2"): MAXSEQ 32→64 = throughput Omni; setara dibuktikan k1 BANDING_ENV LIT_MAXSEQ=32
MAXSEQ = int(os.environ.get("LIT_MAXSEQ", "64")); CHUNK = int(os.environ.get("LIT_CHUNK", "64")); MAXNEW = int(os.environ.get("LIT_MAXNEW", "448")); MAXLEN = int(os.environ.get("LIT_MAXLEN", "8192"))
GPU_UTIL = float(os.environ.get("LIT_GPU_UTIL", "0.90")); QB = int(os.environ.get("LIT_QBATCH", "16" if QBEAMS <= 1 else ("8" if QBEAMS <= 8 else "4")))
RUN = int(os.environ.get("LIT_RUN", "6")); CAP = float(os.environ.get("LIT_CAP", "4.0")); SEGMEN = float(os.environ.get("LIT_SEGMEN", "28"))
# ANGGARAN WAKTU (ketahanan tes privat, user 15 Sep): batas juri 2 jam TERMASUK unzip zip ±63 GB (terukur 408 dtk) + start kontainer. main.py memakai
# BUDGET detik sejak ia mulai (bawaan 6.000 = 100 mnt; sisa ±12 mnt cadangan). Tahap Omni jatah FRAC_OMNI, sisanya tahap Qwen. Bila proyeksi laju melewati
# tenggat, jumlah kandidat DITURUNKAN untuk sisa unit (Omni: NSAMP → minimal 4 → 0; Qwen: beam QBEAMS → 4 → 1) — DICETAK di log (bukan senyap):
# gagal waktu = submisi tanpa skor, jadi degradasi terukur lebih baik daripada kehabisan waktu. Kualitas terukur di dev: N8 0,1629 · N16 0,1597 · beam-4 0,1616.
BUDGET = float(os.environ.get("LIT_BUDGET", "6000")); FRAC_OMNI = float(os.environ.get("LIT_FRAC_OMNI", "0.55"))
SYSMSG = "You are a speech recognition system."
INSTR = ("Transcribe this speech exactly as spoken. The speakers mix Indonesian and Javanese; keep every word in the "
         "language it was spoken and do not translate. Output only the transcript, nothing else.")
STAGE = sys.argv[sys.argv.index("--stage") + 1] if "--stage" in sys.argv else "utama"
# 25 Sep (opsi B user, zip ≤50 GB): model kedua boleh dikirim sbg SELISIH BYTE (assets/<nama>_delta, lib_selisih.py) terhadap model-0 → dirakit
# BIT-IDENTIK ke SRC/<nama>_rakit di awal utama (paralel dgn Omni model-0, di CPU). Bukti bit-identik (sha256) diuji saat kemas.
def _jalur_omni(m):
    if (m / "config.json").exists(): return m, None
    d = m.parent / (m.name + "_delta")
    assert (d / "manifest.json").exists(), f"aset Omni hilang: {m} (juga tanpa {d.name})"   # TANPA fallback
    return SRC / (m.name + "_rakit"), d
OMNI_DELTA = {}
for _k, (_m, _n) in enumerate(OMNI):
    _j, _d = _jalur_omni(_m)
    if _d is not None: OMNI_DELTA[_k] = (_d, OMNI[0][0], _j); OMNI[_k] = (_j, _n)
    else: assert (_j / "config.json").exists(), f"aset Omni hilang: {_j}"
for _q in QMODELS: assert (_q / "config.json").exists(), f"aset Qwen hilang: {_q}"   # TANPA fallback: model kurang = berhenti nyaring
fmt = DATA / "submission_format.csv"; meta = DATA / "test_metadata.csv"
names = [r["audio_filename"] for r in csv.DictReader(open(fmt if fmt.exists() else meta))]
WAV = SRC / "wav16"; WAV.mkdir(exist_ok=True)
import numpy as np, soundfile as sf
def wav_path(name):
    p = WAV / (name + ".wav")
    if not p.exists():
        import librosa
        y, _ = librosa.load(str(DATA / "clips" / name), sr=16000, mono=True); sf.write(str(p), y.astype(np.float32), 16000)
    return str(p)
sys.path.insert(0, str(SRC)); from lib_segmen import segmen as potong
def segmen_klip(p):
    y, sr = sf.read(p, dtype="float32"); assert sr == 16000, p
    if y.ndim > 1: y = y.mean(axis=1)
    return (potong(y, sr, maks=SEGMEN) if SEGMEN > 0 else [y])
def semua_unit(paths):
    """[(idx_klip, idx_unit, audio)] — potongan DETERMINISTIK, identik di tahap A, B, dan utama."""
    U = []
    for ci, p in enumerate(paths):
        for ui, s in enumerate(segmen_klip(p)): U.append((ci, ui, s))
    return U

def simpan_atomik(obj, path):
    """tulis JSON ke .tmp lalu rename → berkas hasil tahap selalu utuh walau subproses dibunuh di tengah (tenggat)."""
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f: json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, path)

# ===== TAHAP A — Omni vLLM: greedy + NSAMP sampel per unit =====
def tahap_omni(paths, out_json, m_omni, nsamp):
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    proc = AutoProcessor.from_pretrained(str(m_omni))
    conv = [{"role": "system", "content": [{"type": "text", "text": SYSMSG}]},
            {"role": "user", "content": [{"type": "audio", "audio": "x.wav"}, {"type": "text", "text": INSTR}]}]
    PROMPT = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    t = time.time()
    llm = LLM(model=str(m_omni), dtype="bfloat16", max_model_len=MAXLEN, max_num_seqs=MAXSEQ, limit_mm_per_prompt={"audio": 1},
              gpu_memory_utilization=GPU_UTIL, seed=0, skip_mm_profiling=True)
    log(f"[A] vLLM siap ({time.time()-t:.0f}s)")
    spg = SamplingParams(temperature=0.0, max_tokens=MAXNEW)
    U = semua_unit(paths); hasil = {}; deadline = float(os.environ.get("LIT_DEADLINE", "1e18")); n_eff = nsamp; t_mulai = time.time(); n_turun = 0; i_ukur = 0
    for i0 in range(0, len(U), CHUNK):
        blok = U[i0:i0 + CHUNK]
        if i0 > i_ukur:   # proyeksi laju dari unit yang selesai SEJAK n_eff terakhir berubah (baseline direset saat turun)
            per_unit = (time.time() - t_mulai) / (i0 - i_ukur); sisa = deadline - time.time(); butuh = per_unit * (len(U) - i0)
            while n_eff > 0 and butuh > sisa:
                n_baru = max(4, n_eff // 2) if n_eff > 4 else 0
                butuh *= (1 + n_baru * 0.44) / (1 + n_eff * 0.44); n_eff = n_baru; n_turun += 1   # 0,44 = biaya 1 sampel relatif thd greedy (dump 1715nb: 0,30/8 = 0,0375 vs 0,086 dtk/klip)
            if n_turun: log(f"[A] ANGGARAN: sisa {sisa:.0f}s, proyeksi {per_unit*(len(U)-i0):.0f}s → NSAMP {n_eff} (turun {n_turun}×)"); n_turun = 0; t_mulai = time.time(); i_ukur = i0
        inputs = [{"prompt": PROMPT, "multi_modal_data": {"audio": [(y, 16000)]}} for _, _, y in blok]
        og = llm.generate(inputs, sampling_params=spg, use_tqdm=False)
        sps = SamplingParams(n=n_eff, temperature=TEMP, max_tokens=MAXNEW, seed=SEED_SAMP) if n_eff > 0 else None
        os_ = llm.generate(inputs, sampling_params=sps, use_tqdm=False) if sps is not None else [None] * len(blok)
        for (ci, ui, y), g, s in zip(blok, og, os_):
            hasil[f"{ci}:{ui}"] = {"g": g.outputs[0].text.replace("\n", " ").strip(),
                                   "s": [c.text.replace("\n", " ").strip() for c in s.outputs] if s is not None else [], "dur": round(len(y) / 16000, 2)}
        simpan_atomik(hasil, str(out_json) + ".parsial"); log(f"[A] omni {min(i0 + CHUNK, len(U))}/{len(U)} unit (NSAMP {n_eff})")
    simpan_atomik(hasil, out_json); log(f"[A] selesai → {out_json}")

# ===== TAHAP B — Qwen3-ASR beam-QBEAMS, QTOPK kandidat per unit (main.py v10 fase A) =====
def tahap_qwen(paths, out_json):
    import torch
    from qwen_asr import Qwen3ASRModel
    U = semua_unit(paths); hasil = {f"{ci}:{ui}": [] for ci, ui, _ in U}; deadline = float(os.environ.get("LIT_DEADLINE", "1e18"))
    for mi, mdir in enumerate(QMODELS):
        t = time.time(); w = Qwen3ASRModel.from_pretrained(str(mdir), dtype=torch.bfloat16, device_map="cuda"); model, proc = w.model, w.processor; model.eval()
        log(f"[B] model {mi+1}/{len(QMODELS)} {mdir.name} dimuat ({time.time()-t:.0f}s)")
        msgs = [{"role": "system", "content": ""}, {"role": "user", "content": [{"type": "audio", "audio": ""}]}]
        prompt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False) + "language Indonesian<asr_text>"
        def dekode(seqs, plen): return [x.replace("\n", " ").strip() for x in proc.batch_decode(seqs[:, plen:], skip_special_tokens=True, clean_up_tokenization_spaces=False)]
        beams = QBEAMS; t_mulai = time.time(); i_ukur = 0
        for i0 in range(0, len(U), QB):
            blok = U[i0:i0 + QB]; wavs = [y for _, _, y in blok]
            if beams > 1 and i0 - i_ukur >= 4 * QB:
                per_unit = (time.time() - t_mulai) / (i0 - i_ukur); sisa = deadline - time.time(); sisa_model = (len(QMODELS) - mi - 1) * len(U) * per_unit
                if per_unit * (len(U) - i0) + sisa_model > sisa:
                    beams = 4 if beams > 4 else 1; t_mulai = time.time(); i_ukur = i0; log(f"[B] ANGGARAN: sisa {sisa:.0f}s → beam {beams}")
            inputs = proc(text=[prompt] * len(wavs), audio=wavs, return_tensors="pt", padding=True).to(model.device).to(model.dtype); plen = inputs["input_ids"].shape[1]
            k = min(QTOPK, beams)
            with torch.no_grad():
                g = model.generate(**inputs, max_new_tokens=MAXNEW, num_beams=beams, num_return_sequences=k, do_sample=False, length_penalty=LP) if beams > 1 else \
                    model.generate(**inputs, max_new_tokens=MAXNEW, do_sample=False)
            txt = dekode(g.sequences if hasattr(g, "sequences") else g, plen); assert len(txt) == len(wavs) * k, (len(txt), len(wavs), k)
            for j, (ci, ui, _) in enumerate(blok): hasil[f"{ci}:{ui}"].extend(txt[j * k:(j + 1) * k])
            if (i0 // QB) % 20 == 0: simpan_atomik(hasil, str(out_json) + ".parsial"); log(f"[B] {mdir.name} {min(i0 + QB, len(U))}/{len(U)} unit")
        del model, w; torch.cuda.empty_cache(); simpan_atomik(hasil, str(out_json) + ".parsial"); log(f"[B] model {mdir.name} selesai")
    simpan_atomik(hasil, out_json); log(f"[B] selesai → {out_json}")

# ===== penjaga loop + K3/K4 (main.py v10 / main_omni.py, disalin utuh) =====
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

# ===== MBR + ROVER tingkat-kata (salinan 76_rover_mbr.py; token = normalize_text resmi lib_teks, sama dgn penilai) =====
# Dev 372 (15 Sep, beku P 0,31 · margin 0,05 · sisipan ≥0,5): N16 0,1578 · N24 0,1566 · N8 0,1581/0,1586 · kandidat beam-4 0,1582 — v10 0,1672; poros MBR saja 0,1605.
from lib_teks import normalize_text
MARGIN = float(os.environ.get("LIT_MARGIN", "0.0"))   # v13: CV 4/4 fold memilih margin 0 utk g2 (76, 21:20)
T_INS = float(os.environ.get("LIT_TINS", "0.5"))
def jaga_run(c):
    ws = (c or "").replace("\n", " ").split()
    return c if maxrun([x.lower() for x in ws]) < RUN else " ".join(ringkas(ws))
def kata(t): return normalize_text(k4(k3(jaga_run(t) or ""))).split()
def lev(a, b):
    if not a: return len(b)
    if not b: return len(a)
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1): cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]
def sejajar(a, b):
    """backtrace Levenshtein (rover_plafon.py): (i_poros, token_b) | (i_poros, None)=hapus | (None, token_b, i)=sisipan sebelum posisi i."""
    n, m = len(a), len(b)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): D[i][0] = i
    for j in range(m + 1): D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    i, j, out = n, m, []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i][j] == D[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            out.append((i - 1, b[j - 1])); i -= 1; j -= 1
        elif j > 0 and D[i][j] == D[i][j - 1] + 1:
            out.append((None, b[j - 1], i)); j -= 1
        else:
            out.append((i - 1, None)); i -= 1
    return out[::-1]
import collections
def rover(pool, wt):
    """poros = pilihan MBR; tiap slot: opsi terbanyak suara menggantikan poros bila suaranya > suara poros + MARGIN; sisipan dipakai bila suara ≥ T_INS + MARGIN."""
    n = len(pool); W = sum(wt)
    best = min(range(n), key=lambda a: sum(wt[b] * lev(pool[a], pool[b]) for b in range(n) if b != a))
    piv = pool[best]
    vs = [collections.Counter() for _ in piv]; vi = [collections.Counter() for _ in range(len(piv) + 1)]
    for c, w in zip(pool, wt):
        ss = [None] * len(piv); si = [None] * (len(piv) + 1)
        for e in sejajar(piv, c):
            if e[0] is not None: ss[e[0]] = e[1]
            elif len(e) == 3:
                k = min(e[2], len(piv)); si[k] = e[1] if si[k] is None else si[k] + " " + e[1]
        for k, o in enumerate(ss): vs[k][o] += w / W
        for k, o in enumerate(si):
            if o: vi[k][o] += w / W
    out = []
    for k in range(len(piv) + 1):
        if vi[k]:
            o, v = vi[k].most_common(1)[0]
            if v >= T_INS + MARGIN: out.extend(o.split())
        if k < len(piv):
            o, v = vs[k].most_common(1)[0]
            pick = o if (o != piv[k] and v > vs[k][piv[k]] + MARGIN) else piv[k]
            if pick is not None: out.append(pick)
    return out, best

RESERVE_ROVER = float(os.environ.get("LIT_RESERVE_ROVER", "900"))   # dtk dicadangkan utk MBR+ROVER+tulis (VPS 1 inti: 2.118 klip ≈ 10 mnt; paralel jauh lebih cepat)
GRACE_OMNI = float(os.environ.get("LIT_GRACE_OMNI", "300"))
def gabung_unit(arg):
    omni_txt, qwen_txt = arg
    om = [kata(x) for x in omni_txt]; bq = [t for t in (kata(x) for x in qwen_txt) if t]
    if not om and not bq: return [], "kosong", False
    if not om: om, bq = bq[:1], bq[1:]
    pool = om + bq; wt = [1.0] * len(om) + [(P_Q / (1 - P_Q)) * len(om) / max(len(bq), 1)] * len(bq)
    if len(pool) == 1: return pool[0], ("q" if not omni_txt else "g"), False
    toks, best = rover(pool, wt)
    return toks, ("q" if best >= len(om) else ("s" if best > 0 else "g")), toks != pool[best]

def utama():
    paths = [wav_path(n) for n in names]; log(f"clips: {len(names)} | smoke={IS_SMOKE} | nsamp={NSAMP} qwen={[q.name for q in QMODELS]} qbeams={QBEAMS} topk={QTOPK} porsi_qwen={P_Q} margin={MARGIN} budget={BUDGET}s")
    U = semua_unit(paths); log(f"units: {len(U)} dari {len(paths)} klip (segmen ≤{SEGMEN}s)")
    import subprocess
    JAS = [SRC / f"tahap_omni{k}.json" for k in range(len(OMNI))]; JB = SRC / "tahap_qwen.json"
    # TENGGAT KERAS (16 Sep, ketahanan runtime): tiap tahap subproses dgn timeout; bila habis → subproses dihentikan, hasil PARSIAL (.parsial, ditulis atomik) dipakai.
    # Unit tanpa kandidat Omni → kandidat Qwen saja; tanpa keduanya → string kosong. Semua degradasi DICETAK (bukan senyap): gagal waktu = submisi tanpa skor.
    batas = {f"omni{k}": T0 + BUDGET * FRAC_OMNI * (k + 1) / len(OMNI) for k in range(len(OMNI))}; batas["qwen"] = T0 + BUDGET - RESERVE_ROVER
    rakit_proc = {}
    for _k, (_d, _a, _j) in OMNI_DELTA.items():   # rakit di latar (CPU) selagi GPU menjalankan Omni model-0
        if (_j / "config.json").exists(): continue
        import multiprocessing as _mp
        def _rk(d=_d, a=_a, j=_j):
            sys.path.insert(0, str(SRC)); import lib_selisih; lib_selisih.rakit(str(d), str(a), str(j), nproc=4, cek_sha=False, log=lambda *x: None)
        rakit_proc[_k] = _mp.get_context("fork").Process(target=_rk); rakit_proc[_k].start(); log(f"[rakit{_k}] mulai (latar)")
    for stage, jf in [(f"omni{k}", JAS[k]) for k in range(len(OMNI))] + [("qwen", JB)]:
        if jf.exists(): log(f"[{stage}] resume: {jf.name} ada"); continue
        if stage.startswith("omni") and int(stage[4:]) in rakit_proc:
            _t = time.time(); rakit_proc[int(stage[4:])].join(); log(f"[rakit{stage[4:]}] selesai (tunggu {time.time()-_t:.0f}s, rc={rakit_proc[int(stage[4:])].exitcode})")
            # 25 Sep (keputusan user "ok cabut"): TANPA fallback — rakit gagal = berhenti nyaring (platform: "inference failed"; job gagal tak memakan jatah)
            assert rakit_proc[int(stage[4:])].exitcode == 0 and (OMNI[int(stage[4:])][0] / "config.json").exists(), "rakit model gagal"
        env = dict(os.environ); env["LIT_DEADLINE"] = str(batas[stage])
        sisa = batas[stage] - time.time() + (GRACE_OMNI if stage.startswith("omni") else 0)
        log(f"[{stage}] mulai; tenggat lunak {batas[stage] - time.time():.0f}s · keras {sisa:.0f}s")
        t = time.time()
        # grup proses sendiri: saat tenggat, SELURUH pohon (termasuk EngineCore vLLM yang memegang GPU) dibunuh, bukan hanya anak langsung
        proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--stage", stage], cwd=str(SRC), env=env, start_new_session=True)
        try:
            rc = proc.wait(timeout=max(60, sisa))
            if rc != 0: log(f"[{stage}] PERINGATAN: subproses keluar rc={rc} → pakai hasil parsial bila ada")
        except subprocess.TimeoutExpired:
            import signal
            try: os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError: pass
            proc.wait(); time.sleep(5)   # beri waktu driver melepas memori GPU
            log(f"[{stage}] DEGRADASI: tenggat keras habis ({time.time()-t:.0f}s) → pohon subproses dibunuh, pakai hasil parsial")
        if not jf.exists() and Path(str(jf) + ".parsial").exists(): os.replace(str(jf) + ".parsial", jf)
        log(f"[{stage}] {time.time()-t:.0f}s · berkas {'ada' if jf.exists() else 'TIDAK ADA'}")
    AS = [json.load(open(j, encoding="utf-8")) if j.exists() else {} for j in JAS]; A = {}
    for k0 in sorted(set().union(*AS)):   # gabung kolam: model pertama yang punya unit = primer (g); model lain menyumbang g+s (degradasi satu model ≠ unit tanpa Omni)
        ada = [a[k0] for a in AS if k0 in a]
        A[k0] = {"g": ada[0]["g"], "s": list(ada[0]["s"]) + [x for e in ada[1:] for x in [e["g"]] + list(e["s"])]}
    B = json.load(open(JB, encoding="utf-8")) if JB.exists() else {}
    tugas = []; n_tanpa_omni = n_tanpa_qwen = 0
    for ci, ui, y in U:
        k = f"{ci}:{ui}"; a = A.get(k); bq = B.get(k, [])
        n_tanpa_omni += a is None; n_tanpa_qwen += not bq
        tugas.append((ci, ([a["g"]] + a["s"]) if a else [], bq))
    log(f"kandidat: unit tanpa Omni {n_tanpa_omni} · tanpa Qwen {n_tanpa_qwen} dari {len(U)}")
    import multiprocessing as mp
    t = time.time(); nproc = max(1, min(32, (os.cpu_count() or 2)))
    with mp.get_context("fork").Pool(nproc) as pool:   # proses utama tak pernah menyentuh CUDA → fork aman; tiap unit independen
        keluaran = pool.map(gabung_unit, [(o, q) for _, o, q in tugas], chunksize=8)
    teks = [[] for _ in paths]; n_q = n_s = n_ubah = n_kosong = 0
    for (ci, _, _), (toks, jenis, ubah) in zip(tugas, keluaran):
        teks[ci].append(" ".join(toks)); n_q += jenis == "q"; n_s += jenis == "s"; n_ubah += ubah; n_kosong += jenis == "kosong"
    log(f"MBR+ROVER ({nproc} proses, {time.time()-t:.0f}s): poros Qwen {n_q} · sampel Omni {n_s} · kosong {n_kosong} dari {len(U)} unit; ROVER mengubah poros di {n_ubah}")
    final = [re.sub(r"\s+", " ", " ".join(t for t in teks[ci] if t)).strip() for ci in range(len(paths))]
    assert len(final) == len(names), "jumlah hipotesis != jumlah klip"
    def _write(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["audio_filename", "transcript"]); [w.writerow([n, t]) for n, t in zip(names, final)]
        return path
    try: out = _write(OUT)
    except PermissionError: out = _write(SRC / "submission.csv")
    log(f"wrote {len(final)} rows → {out}")

if __name__ == "__main__":
    if STAGE.startswith("omni") and int(STAGE[4:]) in OMNI_DELTA: assert (OMNI[int(STAGE[4:])][0] / "config.json").exists(), "model rakit belum ada"
    if STAGE.startswith("omni"): _k = int(STAGE[4:]); tahap_omni([wav_path(n) for n in names], SRC / f"tahap_omni{_k}.json", OMNI[_k][0], OMNI[_k][1])
    elif STAGE == "qwen": tahap_qwen([wav_path(n) for n in names], SRC / "tahap_qwen.json")
    else: utama()
