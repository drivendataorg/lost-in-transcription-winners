"""Lost in Transcription — Indonesian-Javanese track. Recipe v14 (17 Sep 2026) = v13 + DUA anggota ROVER zero-shot keluarga lain + Qwen lewat vLLM:
(C) Whisper-large-v3 zero-shot (faster-whisper 1.2.1 = image juri, MIT; greedy, language=id, long-form per klip → teks segmen dibagi ke unit menurut stempel waktu;
porsi suara P_W), (D) omniASR-LLM-3B zero-shot (Apache-2.0; port transformers murni omni_hf.py, greedy per unit, jav_Latn; porsi P_A; opsional bila aset ada).
Tahap Qwen memakai backend vLLM (qwen_asr 0.0.6 Qwen3ASRModel.LLM; uji 2225qv: 0,08 dtk/klip/model, beda vs transformers = 1 klip loop) → hemat ±28 mnt utk anggota baru.
Bukti (17 Sep, dev 372): 86 Whisper+omniASR (P_W 0,15, P_A 0,05) Δ −0,55 poin vs v13 (CV −0,43, 0/4 penutur memburuk); zero-shot keluarga SAMA ≈ 0.
Warisan v13 (15 Sep 2026): MBR + ROVER tingkat-kata atas Omni (greedy+sampel) + BEBERAPA model Qwen3-ASR (greedy, 1 kandidat/model).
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
# 18 Sep 21:50 (forum t25, panitia: "No" utk log statistik agregat tes; batas log "to prevent data exfiltration"): statistik TURUNAN data tes
# (jumlah unit/klip, progres, laju, waktu tahap, hitungan kandidat) HANYA dicetak di uji k1 dev (LIT_DIAG=1). Paket kiriman: nama tahap + bendera saja.
def logs(*a):
    if os.environ.get("LIT_DIAG", "0") == "1" or globals().get("DIAG"): log(*a)
M_OMNI = Path(os.environ.get("LIT_MODEL_OMNI", ASSETS / "model"))   # = layout zip v11 (assets/model = Omni gabungan s2); Qwen v10 ditambahkan sbg assets/model_qwen
M_QWEN = Path(os.environ.get("LIT_MODEL_QWEN", ASSETS / "model_qwen"))
# v13 (15 Sep 21:30): kandidat Qwen = GREEDY dari beberapa model yang dilatih BERBEDA (keragaman model > kedalaman beam; dev: v10+podcast greedy 0,1558 vs beam-16 1 model 0,1573)
QMODELS = [ASSETS / d for d in os.environ.get("LIT_QMODELS", "model_qwen,model_qwen_pod").split(",") if d]
NSAMP = int(os.environ.get("LIT_NSAMP", "16")); TEMP = float(os.environ.get("LIT_TEMP", "0.7")); SEED_SAMP = int(os.environ.get("LIT_SEED", "14"))
# PORSI SUARA Qwen P_Q tetap (73_mbr_porsi + 72_ketahanan, 15 Sep): bobot kandidat Qwen = P_Q/(1−P_Q)·(jumlah kandidat Omni)/(jumlah kandidat Qwen).
# Bobot TETAP w=2 terbukti rapuh (N16 −0,75 tapi N8 +0,10/+0,18 vs v10); porsi 0,31 stabil lintas N 4–24 dan 2 benih (N8 0,1618/0,1628 · N16 0,1605 · N24 0,1605).
QBEAMS = int(os.environ.get("LIT_QBEAMS", "1")); QTOPK = int(os.environ.get("LIT_QTOPK", "1")); P_Q = float(os.environ.get("LIT_PQ", "0.31")); LP = float(os.environ.get("LIT_LP", "1.2"))
MAXSEQ = int(os.environ.get("LIT_MAXSEQ", "32")); CHUNK = int(os.environ.get("LIT_CHUNK", "64")); MAXNEW = int(os.environ.get("LIT_MAXNEW", "448")); MAXLEN = int(os.environ.get("LIT_MAXLEN", "8192"))
GPU_UTIL = float(os.environ.get("LIT_GPU_UTIL", "0.90")); QB = int(os.environ.get("LIT_QBATCH", "16" if QBEAMS <= 1 else ("8" if QBEAMS <= 8 else "4")))
RUN = int(os.environ.get("LIT_RUN", "6")); CAP = float(os.environ.get("LIT_CAP", "4.0")); SEGMEN = float(os.environ.get("LIT_SEGMEN", "28"))
# v14: porsi suara anggota zero-shot (DIKUNCI dari 86 sebelum dump paket): Whisper P_W, omniASR P_A (0 = anggota tidak dipakai, aset boleh tidak ada)
# porsi DIBACA dari assets/lit_konfig.json yang ditulis job kemas (eksplisit, tanpa tebakan dari ada/tidaknya aset); env LIT_PW/LIT_PA hanya utk uji lokal
_KONF = json.load(open(ASSETS / "lit_konfig.json", encoding="utf-8")) if (ASSETS / "lit_konfig.json").exists() else None
assert _KONF is not None or ("LIT_PW" in os.environ and "LIT_PA" in os.environ), "assets/lit_konfig.json hilang (job kemas menulisnya) dan LIT_PW/LIT_PA tak diberikan"
P_W = float(os.environ.get("LIT_PW", (_KONF or {}).get("P_W", 0.0))); P_A = float(os.environ.get("LIT_PA", (_KONF or {}).get("P_A", 0.0)))
WH_LANG = os.environ.get("LIT_WH_LANG", (_KONF or {}).get("WH_LANG", "id")); OA_LANG = os.environ.get("LIT_OA_LANG", (_KONF or {}).get("OA_LANG", "jav_Latn"))
# 18 Sep: dekode Whisper mengikuti varian dev yang dipilih (uji_fw 0125fv: beam5+prompt 0,2213 vs greedy 0,2798) — prompt DITULIS MANUAL, bukan teks dev
WH_BEAM = int(os.environ.get("LIT_WH_BEAM", (_KONF or {}).get("WH_BEAM", 1))); WH_PROMPT = os.environ.get("LIT_WH_PROMPT", (_KONF or {}).get("WH_PROMPT") or "") or None
# omniASR bisa LEBIH DARI SATU model (95: 3B 0,05 + 7B 0,05); konfig: {"OA": [["model_omniasr", 0.05], ["model_omniasr7", 0.05]]}; P_A lama = satu model
OA_LIST = (_KONF or {}).get("OA") or ([["model_omniasr", float(os.environ.get("LIT_PA", (_KONF or {}).get("P_A", 0.0)))]] if float(os.environ.get("LIT_PA", (_KONF or {}).get("P_A", 0.0))) > 0 else [])
M_WH = Path(os.environ.get("LIT_MODEL_WHISPER", ASSETS / "model_whisper")); M_OA = Path(os.environ.get("LIT_MODEL_OMNIASR", ASSETS / "model_omniasr"))
P_A = sum(float(w) for _, w in OA_LIST)   # total porsi omniASR (semua model)
QWEN_VLLM = os.environ.get("LIT_QWEN_VLLM", "1") == "1"
# 18 Sep: konfig boleh menimpa NSAMP dan QWEN_VLLM (uji varian skala B lewat k1 KONFIG_B64, tanpa kemas ulang) — SESUDAH keduanya didefinisikan
if _KONF and "NSAMP" in _KONF: NSAMP = int(_KONF["NSAMP"])
if _KONF and "QWEN_VLLM" in _KONF: QWEN_VLLM = bool(_KONF["QWEN_VLLM"])
DIAG = os.environ.get("LIT_DIAG", "0") == "1"   # main_v14_diag.py = varian uji k1 (DIAG=1): salin tahap_*.json ke folder submission
OA_MAXNEW = int(os.environ.get("LIT_OA_MAXNEW", "0"))   # 27 Sep: 0 = adaptif per batch min(1024, 60+24×detik) (resep nah; 512 memotong unit panjang); OA_BATCH = int(os.environ.get("LIT_OA_BATCH", "32"))
# ANGGARAN WAKTU (ketahanan tes privat, user 15 Sep): batas juri 2 jam TERMASUK unzip zip ±63 GB (terukur 408 dtk) + start kontainer. main.py memakai
# BUDGET detik sejak ia mulai (bawaan 6.000 = 100 mnt; sisa ±12 mnt cadangan). Tahap Omni jatah FRAC_OMNI, sisanya tahap Qwen. Bila proyeksi laju melewati
# tenggat, jumlah kandidat DITURUNKAN untuk sisa unit (Omni: NSAMP → minimal 4 → 0; Qwen: beam QBEAMS → 4 → 1) — DICETAK di log (bukan senyap):
# gagal waktu = submisi tanpa skor, jadi degradasi terukur lebih baik daripada kehabisan waktu. Kualitas terukur di dev: N8 0,1629 · N16 0,1597 · beam-4 0,1616.
BUDGET = float(os.environ.get("LIT_BUDGET", "6000")); FRAC_OMNI = float(os.environ.get("LIT_FRAC_OMNI", "0.70"))
# v14 jatah kumulatif: Omni 0,50 · Qwen(vLLM) 0,60 · Whisper 0,75 · omniASR sisa−RESERVE. Tiap tahap subproses dgn tenggat keras (v13) → parsial dipakai, DICETAK.
# 17 Sep 24:00 (Whisper paralel dgn Omni): garis waktu terukur Omni ±51 mnt (+Whisper ±24 mnt di sampingnya) → Qwen ±5 → omniASR batch ±15 → ROVER ±2 ≈ 73 mnt dari 100.
# Tenggat = pelindung skor-nol, BUKAN rencana: jatah dibuat longgar agar TIDAK terpicu (k1 wajib log tanpa DEGRADASI/ANGGARAN).
FRAC_QWEN = float(os.environ.get("LIT_FRAC_QWEN", "0.80")); FRAC_WH = float(os.environ.get("LIT_FRAC_WH", "0.70"))
SYSMSG = "You are a speech recognition system."
INSTR = ("Transcribe this speech exactly as spoken. The speakers mix Indonesian and Javanese; keep every word in the "
         "language it was spoken and do not translate. Output only the transcript, nothing else.")
STAGE = sys.argv[sys.argv.index("--stage") + 1] if "--stage" in sys.argv else "utama"
assert (M_OMNI / "config.json").exists(), f"aset Omni hilang: {M_OMNI}"
for _q in QMODELS: assert (_q / "config.json").exists(), f"aset Qwen hilang: {_q}"   # TANPA fallback: model kurang = berhenti nyaring
if P_W > 0: assert (M_WH / "model.bin").exists(), f"aset Whisper hilang: {M_WH}"
for _d, _w in OA_LIST:
    if _w > 0: assert (ASSETS / _d / "omni_config.json").exists() and list((ASSETS / _d).glob("*.model")), f"aset omniASR hilang: {ASSETS / _d}"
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
def tahap_omni(paths, out_json):
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    proc = AutoProcessor.from_pretrained(str(M_OMNI))
    conv = [{"role": "system", "content": [{"type": "text", "text": SYSMSG}]},
            {"role": "user", "content": [{"type": "audio", "audio": "x.wav"}, {"type": "text", "text": INSTR}]}]
    PROMPT = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    t = time.time()
    llm = LLM(model=str(M_OMNI), dtype="bfloat16", max_model_len=MAXLEN, max_num_seqs=MAXSEQ, limit_mm_per_prompt={"audio": 1},
              gpu_memory_utilization=GPU_UTIL, seed=0, skip_mm_profiling=True)
    log(f"[A] vLLM siap ({time.time()-t:.0f}s)"); (SRC / "omni_siap.flag").write_text("ok")   # jalur samping Whisper baru boleh mulai sesudah vLLM memesan memorinya
    spg = SamplingParams(temperature=0.0, max_tokens=MAXNEW)
    U = semua_unit(paths); hasil = {}; deadline = float(os.environ.get("LIT_DEADLINE", "1e18")); n_eff = NSAMP; t_mulai = time.time(); n_turun = 0; i_ukur = 0
    for i0 in range(0, len(U), CHUNK):
        blok = U[i0:i0 + CHUNK]
        if i0 > i_ukur:   # proyeksi laju dari unit yang selesai SEJAK n_eff terakhir berubah (baseline direset saat turun)
            per_unit = (time.time() - t_mulai) / (i0 - i_ukur); sisa = deadline - time.time(); butuh = per_unit * (len(U) - i0)
            while n_eff > 0 and butuh > sisa:
                n_baru = max(4, n_eff // 2) if n_eff > 4 else 0
                butuh *= (1 + n_baru * 0.44) / (1 + n_eff * 0.44); n_eff = n_baru; n_turun += 1   # 0,44 = biaya 1 sampel relatif thd greedy (dump 1715nb: 0,30/8 = 0,0375 vs 0,086 dtk/klip)
            if n_turun: log(f"[A] DEGRADASI ANGGARAN: NSAMP → {n_eff}"); logs(f"[A] sisa {sisa:.0f}s, proyeksi {per_unit*(len(U)-i0):.0f}s (turun {n_turun}×)"); n_turun = 0; t_mulai = time.time(); i_ukur = i0
        inputs = [{"prompt": PROMPT, "multi_modal_data": {"audio": [(y, 16000)]}} for _, _, y in blok]
        og = llm.generate(inputs, sampling_params=spg, use_tqdm=False)
        sps = SamplingParams(n=n_eff, temperature=TEMP, max_tokens=MAXNEW, seed=SEED_SAMP) if n_eff > 0 else None
        os_ = llm.generate(inputs, sampling_params=sps, use_tqdm=False) if sps is not None else [None] * len(blok)
        for (ci, ui, y), g, s in zip(blok, og, os_):
            hasil[f"{ci}:{ui}"] = {"g": g.outputs[0].text.replace("\n", " ").strip(),
                                   "s": [c.text.replace("\n", " ").strip() for c in s.outputs] if s is not None else [], "dur": round(len(y) / 16000, 2)}
        simpan_atomik(hasil, str(out_json) + ".parsial"); logs(f"[A] omni {min(i0 + CHUNK, len(U))}/{len(U)} unit (NSAMP {n_eff})")
    simpan_atomik(hasil, out_json); log(f"[A] selesai → {out_json}")

# ===== TAHAP B — Qwen3-ASR beam-QBEAMS, QTOPK kandidat per unit (main.py v10 fase A) =====
def tahap_qwen(paths, out_json):
    import torch
    from qwen_asr import Qwen3ASRModel
    U = semua_unit(paths); hasil = {f"{ci}:{ui}": [] for ci, ui, _ in U}; deadline = float(os.environ.get("LIT_DEADLINE", "1e18"))
    for mi, mdir in enumerate(QMODELS):
        t = time.time(); w = Qwen3ASRModel.from_pretrained(str(mdir), dtype=torch.bfloat16, device_map="cuda", attn_implementation="flash_attention_2")   # 19 Sep ATURAN USER: sdpa haram (jalur HF ini tak aktif di paket; QWEN_VLLM=1); model, proc = w.model, w.processor; model.eval()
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
                    beams = 4 if beams > 4 else 1; t_mulai = time.time(); i_ukur = i0; log(f"[B] DEGRADASI ANGGARAN: beam → {beams}"); logs(f"[B] sisa {sisa:.0f}s")
            inputs = proc(text=[prompt] * len(wavs), audio=wavs, return_tensors="pt", padding=True).to(model.device).to(model.dtype); plen = inputs["input_ids"].shape[1]
            k = min(QTOPK, beams)
            with torch.no_grad():
                g = model.generate(**inputs, max_new_tokens=MAXNEW, num_beams=beams, num_return_sequences=k, do_sample=False, length_penalty=LP) if beams > 1 else \
                    model.generate(**inputs, max_new_tokens=MAXNEW, do_sample=False)
            txt = dekode(g.sequences if hasattr(g, "sequences") else g, plen); assert len(txt) == len(wavs) * k, (len(txt), len(wavs), k)
            for j, (ci, ui, _) in enumerate(blok): hasil[f"{ci}:{ui}"].extend(txt[j * k:(j + 1) * k])
            if (i0 // QB) % 20 == 0: simpan_atomik(hasil, str(out_json) + ".parsial"); logs(f"[B] {mdir.name} {min(i0 + QB, len(U))}/{len(U)} unit")
        del model, w; torch.cuda.empty_cache(); simpan_atomik(hasil, str(out_json) + ".parsial"); log(f"[B] model {mdir.name} selesai")
    simpan_atomik(hasil, out_json); log(f"[B] selesai → {out_json}")

# ===== TAHAP B' — Qwen3-ASR GREEDY lewat vLLM (uji_qwen_vllm.py 2225qv: Qwen3ASRModel.LLM; prompt _build_text_prompt; bersih sesudah <asr_text>) =====
def tahap_qwen_vllm(paths, out_json, mi):
    from qwen_asr import Qwen3ASRModel
    from vllm import SamplingParams
    mdir = QMODELS[mi]; U = semua_unit(paths); hasil = {}; deadline = float(os.environ.get("LIT_DEADLINE", "1e18"))
    t = time.time()
    w = Qwen3ASRModel.LLM(model=str(mdir), max_inference_batch_size=CHUNK, max_new_tokens=MAXNEW, dtype="bfloat16", gpu_memory_utilization=GPU_UTIL,
                          max_num_seqs=MAXSEQ, limit_mm_per_prompt={"audio": 1}, seed=0)
    log(f"[B'] vLLM Qwen {mi+1}/{len(QMODELS)} {mdir.name} siap ({time.time()-t:.0f}s)")
    prompt = w._build_text_prompt(context="", force_language="Indonesian"); sp = SamplingParams(temperature=0.0, max_tokens=MAXNEW)
    def bersih(x):
        x = x.split("<asr_text>")[-1]
        for tok in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"): x = x.replace(tok, " ")
        return x.replace("\n", " ").strip()
    for i0 in range(0, len(U), CHUNK):
        if time.time() > deadline: log(f"[B'] DEGRADASI: tenggat lunak habis → sisa unit tanpa kandidat Qwen model ini"); logs(f"[B'] di unit {i0}/{len(U)}"); break
        blok = U[i0:i0 + CHUNK]
        outs = w.model.generate([{"prompt": prompt, "multi_modal_data": {"audio": [y]}} for _, _, y in blok], sampling_params=sp, use_tqdm=False)
        for (ci, ui, _), o in zip(blok, outs): hasil[f"{ci}:{ui}"] = bersih(o.outputs[0].text)
        simpan_atomik(hasil, str(out_json) + ".parsial"); logs(f"[B'] {mdir.name} {min(i0 + CHUNK, len(U))}/{len(U)} unit")
    simpan_atomik(hasil, out_json); log(f"[B'] selesai → {out_json}")

# ===== TAHAP C — Whisper-large-v3 zero-shot (faster-whisper, = uji_fw 2200fw): long-form per klip, segmen → unit menurut stempel waktu =====
def tahap_whisper(paths, out_json):
    from faster_whisper import WhisperModel
    t = time.time(); m = WhisperModel(str(M_WH), device="cuda", compute_type="float16"); log(f"[C] faster-whisper siap ({time.time()-t:.0f}s)")
    hasil = {}; deadline = float(os.environ.get("LIT_DEADLINE", "1e18")); t1 = time.time()
    for ci, p in enumerate(paths):
        if time.time() > deadline: log(f"[C] DEGRADASI: tenggat lunak habis → sisa klip tanpa kandidat Whisper"); logs(f"[C] di klip {ci}/{len(paths)}"); break
        segs_audio = segmen_klip(p); batas = []; acc = 0.0
        for y in segs_audio: acc += len(y) / 16000.0; batas.append(acc)
        teks = [[] for _ in segs_audio]
        segs, _ = m.transcribe(p, language=WH_LANG, beam_size=WH_BEAM, best_of=WH_BEAM, temperature=0.0, vad_filter=False, condition_on_previous_text=False, initial_prompt=WH_PROMPT)
        for sg in segs:
            mid = 0.5 * (sg.start + sg.end); ui = next((k for k, b in enumerate(batas) if mid < b), len(batas) - 1)
            t_ = sg.text.strip()
            if t_: teks[ui].append(t_)
        for ui in range(len(segs_audio)): hasil[f"{ci}:{ui}"] = " ".join(teks[ui])
        if (ci + 1) % 100 == 0 or ci + 1 == len(paths): simpan_atomik(hasil, str(out_json) + ".parsial"); logs(f"[C] whisper {ci+1}/{len(paths)} klip ({(time.time()-t1)/(ci+1):.2f} dtk/klip)")
    simpan_atomik(hasil, out_json); log(f"[C] selesai → {out_json}")

# ===== TAHAP D — omniASR-LLM-3B zero-shot (port transformers murni, omni_hf.py di src; greedy per unit) =====
def tahap_omniasr(paths, out_json, mi=0):
    import torch, sentencepiece as spm
    from omni_hf import muat
    M_OA = ASSETS / OA_LIST[mi][0]
    _cfg8 = json.load(open(M_OA / "omni_config.json", encoding="utf-8")).get("int8", False)   # bobot int8 (zip ½ ukuran) → dekuantisasi saat muat
    from omni_hf import muat_int8
    t = time.time(); m = (muat_int8 if _cfg8 else muat)(str(M_OA), device="cuda", dtype=torch.bfloat16); sp = spm.SentencePieceProcessor(model_file=str(next(M_OA.glob("*.model"))))
    assert sp.get_piece_size() == m.cfg["vocab"], (sp.get_piece_size(), m.cfg["vocab"]); lid = m.cfg["lang_ids"][OA_LANG]; log(f"[D{mi}] omniASR {M_OA.name} siap ({time.time()-t:.0f}s) lang {OA_LANG} int8={_cfg8}")
    U = semua_unit(paths); hasil = {}; deadline = float(os.environ.get("LIT_DEADLINE", "1e18")); t1 = time.time()
    # 17 Sep: bs1 ±2,9 dtk/klip (3B) tak muat anggaran → transcribe_batch (setara bs1 di fp32, diuji) diurut panjang = jalur dump_dev --batch yang divonis di 88
    urut = sorted(range(len(U)), key=lambda j: len(U[j][2]))
    for b0 in range(0, len(urut), OA_BATCH):
        if time.time() > deadline: log(f"[D{mi}] DEGRADASI: tenggat lunak habis → sisa unit tanpa kandidat omniASR"); logs(f"[D{mi}] di unit {b0}/{len(U)}"); break
        blok = urut[b0:b0 + OA_BATCH]
        TT = m.transcribe_batch([torch.from_numpy(np.ascontiguousarray(U[j][2])) for j in blok], lid, max_new=(OA_MAXNEW or min(1024, int(60 + 24 * max(len(U[j][2]) for j in blok) / 16000))))
        for j, toks in zip(blok, TT): hasil[f"{U[j][0]}:{U[j][1]}"] = sp.decode(toks).strip()
        simpan_atomik(hasil, str(out_json) + ".parsial"); logs(f"[D{mi}] omniASR {min(b0 + OA_BATCH, len(U))}/{len(U)} unit ({time.time()-t1:.0f} dtk)")
    simpan_atomik(hasil, out_json); log(f"[D{mi}] selesai → {out_json}")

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
POROS = os.environ.get("LIT_POROS", "mbr")   # 28 Sep 12:xx (uji "tuas ke 0,19"; sama persis dgn main_kolam3w.py): "mbr" = bawaan (jarak berbobot ke SEMUA kandidat);
# "lintas" = poros dari jarak ke kandidat KELUARGA LAIN saja (Qwen/omniASR/Whisper); "campur:α" = jarak ke sesama Omni dikali α. Tanpa kandidat lain → mbr. Voting tak berubah.
def rover(pool, wt, n_om=None):
    """poros = pilihan MBR (atau varian LIT_POROS); tiap slot: opsi terbanyak suara menggantikan poros bila suaranya > suara poros + MARGIN; sisipan dipakai bila suara ≥ T_INS + MARGIN."""
    n = len(pool); W = sum(wt)
    if POROS != "mbr" and n_om is not None and n_om < n:
        alpha = 0.0 if POROS == "lintas" else float(POROS.split(":")[1])
        best = min(range(n), key=lambda a: sum((wt[b] * (alpha if b < n_om else 1.0)) * lev(pool[a], pool[b]) for b in range(n) if b != a))
    else:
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
    omni_txt, qwen_txt, wh_txt, oa_txt = arg
    om = [kata(x) for x in omni_txt]; bq = [t for t in (kata(x) for x in qwen_txt) if t]
    bw = [t for t in (kata(x) for x in wh_txt) if t] if P_W > 0 else []
    # 28 Sep: kandidat omniASR boleh DAFTAR (greedy + sampel N, porsi w dibagi rata spt kandidat Omni); string = perilaku lama persis
    ba = [([t for t in (kata(y) for y in (x if isinstance(x, list) else [x])) if t], float(w)) for x, (_, w) in zip(oa_txt, OA_LIST)] if OA_LIST else []   # per model omniASR: (kandidat, porsi)
    if not om and not bq and not bw and not any(g for g, _ in ba): return [], "kosong", False
    if not om:
        src_ = bq or bw or next((g for g, _ in ba if g), [])
        om, rest = src_[:1], src_[1:]; del src_[:]; src_.extend(rest)
    pw = P_W if bw else 0.0; pa_ = [(g, w) for g, w in ba if g]
    W = len(om) / (1 - P_Q - pw - sum(w for _, w in pa_))   # bobot total; Omni tiap kandidat 1 → Qwen P_Q·W, Whisper P_W·W, tiap omniASR w·W
    wt = [1.0] * len(om) + ([P_Q * W / len(bq)] * len(bq) if bq else []) + ([pw * W / len(bw)] * len(bw) if bw else [])
    pool = om + bq + bw
    for g, w in pa_: wt += [w * W / len(g)] * len(g); pool += g
    if len(pool) == 1: return pool[0], ("q" if not omni_txt else "g"), False
    toks, best = rover(pool, wt, len(om))
    n1, n2, n3 = len(om), len(om) + len(bq), len(om) + len(bq) + len(bw)
    jenis = "g" if best == 0 else ("s" if best < n1 else ("q" if best < n2 else ("w" if best < n3 else "a")))
    return toks, jenis, toks != pool[best]

def utama():
    paths = [wav_path(n) for n in names]; log(f"smoke={IS_SMOKE} | nsamp={NSAMP} qwen={[q.name for q in QMODELS]} qbeams={QBEAMS} topk={QTOPK} porsi_qwen={P_Q} margin={MARGIN} budget={BUDGET}s")
    U = semua_unit(paths); logs(f"clips {len(names)} · units: {len(U)} dari {len(paths)} klip (segmen ≤{SEGMEN}s)")
    import subprocess
    JA, JB = SRC / "tahap_omni.json", SRC / "tahap_qwen.json"; JW = SRC / "tahap_whisper.json"
    JD = [SRC / f"tahap_omniasr{mi}.json" for mi in range(len(OA_LIST))]
    JQ = [SRC / f"tahap_qwen{mi}.json" for mi in range(len(QMODELS))]
    # TENGGAT KERAS (16 Sep, ketahanan runtime): tiap tahap subproses dgn timeout; bila habis → subproses dihentikan, hasil PARSIAL (.parsial, ditulis atomik) dipakai.
    # Unit tanpa kandidat Omni → kandidat Qwen saja; tanpa keduanya → string kosong. Semua degradasi DICETAK (bukan senyap): gagal waktu = submisi tanpa skor.
    batas = {"omni": T0 + BUDGET * FRAC_OMNI, "qwen": T0 + BUDGET * FRAC_QWEN, "whisper": T0 + BUDGET - RESERVE_ROVER, "omniasr": T0 + BUDGET - RESERVE_ROVER}
    # 18 Sep (k1 0130k1: Whisper OOM di samping vLLM 0,90 → 408/408 unit TANPA Whisper): jalur paralel DIPINDAH ke samping tahap omniASR (dua-duanya BUKAN vLLM;
    # ct2 ±5 GB + omniASR 3B ±21 GB / 7B ±27 GB muat di 80 GB). Keluaran tetap identik (dekode masing-masing deterministik). LIT_WH_PARALEL=0 → berurutan.
    WH_PARALEL = os.environ.get("LIT_WH_PARALEL", "1") == "1" and P_W > 0
    urutan = [("omni", JA)] + ([(f"qwen{mi}", JQ[mi]) for mi in range(len(QMODELS))] if QWEN_VLLM else [("qwen", JB)]) + ([("whisper", JW)] if P_W > 0 and not WH_PARALEL else []) + [(f"omniasr{mi}", JD[mi]) for mi in range(len(OA_LIST)) if OA_LIST[mi][1] > 0]
    (SRC / "omni_siap.flag").unlink(missing_ok=True); wh_proc = None
    log(f"v14: urutan tahap {[s for s, _ in urutan]} · whisper paralel={WH_PARALEL} · P_W={P_W} P_A={P_A} qwen_vllm={QWEN_VLLM}")
    for stage, jf in urutan:
        if jf.exists(): log(f"[{stage}] resume: {jf.name} ada"); continue
        kunci = "qwen" if stage.startswith("qwen") else ("omniasr" if stage.startswith("omniasr") else stage)
        env = dict(os.environ); env["LIT_DEADLINE"] = str(batas[kunci])
        sisa = batas[kunci] - time.time() + (GRACE_OMNI if stage == "omni" else 0)
        log(f"[{stage}] mulai"); logs(f"[{stage}] tenggat lunak {batas[kunci] - time.time():.0f}s · keras {sisa:.0f}s")
        t = time.time()
        # grup proses sendiri: saat tenggat, SELURUH pohon (termasuk EngineCore vLLM yang memegang GPU) dibunuh, bukan hanya anak langsung
        if stage.startswith("omniasr") and WH_PARALEL and wh_proc is None and not JW.exists():
            env_w = dict(os.environ); env_w["LIT_DEADLINE"] = str(batas["whisper"])
            wh_proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--stage", "whisper"], cwd=str(SRC), env=env_w, start_new_session=True); t_wh = time.time()
            log(f"[whisper] PARALEL mulai di samping {stage} (tanpa vLLM di GPU)")
        proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--stage", stage], cwd=str(SRC), env=env, start_new_session=True)
        try:
            rc = proc.wait(timeout=max(60, sisa))
            if rc != 0: log(f"[{stage}] PERINGATAN: subproses keluar rc={rc} → pakai hasil parsial bila ada")
        except subprocess.TimeoutExpired:
            import signal
            try: os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError: pass
            proc.wait(); time.sleep(5)   # beri waktu driver melepas memori GPU
            log(f"[{stage}] DEGRADASI: tenggat keras habis → pohon subproses dibunuh, pakai hasil parsial")
        if not jf.exists() and Path(str(jf) + ".parsial").exists(): os.replace(str(jf) + ".parsial", jf)
        log(f"[{stage}] selesai · berkas {'ada' if jf.exists() else 'TIDAK ADA'}"); logs(f"[{stage}] {time.time()-t:.0f}s")
        if wh_proc is not None and stage == urutan[-1][0]:   # tahap terakhir (omniASR terakhir) selesai → tunggu jalur Whisper
            try:
                rc = wh_proc.wait(timeout=max(60, batas["whisper"] - time.time()))
                if rc != 0: log(f"[whisper] PERINGATAN: subproses keluar rc={rc} → pakai hasil parsial bila ada")
            except subprocess.TimeoutExpired:
                import signal
                try: os.killpg(wh_proc.pid, signal.SIGKILL)
                except ProcessLookupError: pass
                wh_proc.wait(); time.sleep(5); log(f"[whisper] DEGRADASI: tenggat keras habis → pohon subproses dibunuh, pakai hasil parsial")
            if not JW.exists() and Path(str(JW) + ".parsial").exists(): os.replace(str(JW) + ".parsial", JW)
            log(f"[whisper] paralel selesai · berkas {'ada' if JW.exists() else 'TIDAK ADA'}"); logs(f"[whisper] {time.time()-t_wh:.0f}s"); wh_proc = None
    A = json.load(open(JA, encoding="utf-8")) if JA.exists() else {}
    if QWEN_VLLM:
        B = {}
        for jq in JQ:
            if jq.exists():
                for k, v in json.load(open(jq, encoding="utf-8")).items(): B.setdefault(k, []).append(v)
    else: B = json.load(open(JB, encoding="utf-8")) if JB.exists() else {}
    Wd = json.load(open(JW, encoding="utf-8")) if JW.exists() else {}
    Dd = [json.load(open(j, encoding="utf-8")) if j.exists() else {} for j in JD]
    tugas = []; n_tanpa_omni = n_tanpa_qwen = n_tanpa_w = n_tanpa_a = 0
    for ci, ui, y in U:
        k = f"{ci}:{ui}"; a = A.get(k); bq = [t for t in B.get(k, []) if t]; bw = [Wd[k]] if Wd.get(k) else []; ba = [(d.get(k) or "") for d in Dd]
        n_tanpa_omni += a is None; n_tanpa_qwen += not bq; n_tanpa_w += not bw; n_tanpa_a += not any(ba)
        tugas.append((ci, ([a["g"]] + a["s"]) if a else [], bq, bw, ba))
    logs(f"kandidat: unit tanpa Omni {n_tanpa_omni} · tanpa Qwen {n_tanpa_qwen} · tanpa Whisper {n_tanpa_w} · tanpa omniASR {n_tanpa_a} dari {len(U)}")
    import multiprocessing as mp
    t = time.time(); nproc = max(1, min(32, (os.cpu_count() or 2)))
    with mp.get_context("fork").Pool(nproc) as pool:   # proses utama tak pernah menyentuh CUDA → fork aman; tiap unit independen
        keluaran = pool.map(gabung_unit, [(o, q, w_, a_) for _, o, q, w_, a_ in tugas], chunksize=8)
    teks = [[] for _ in paths]; n_q = n_s = n_w = n_a = n_ubah = n_kosong = 0
    for (ci, _, _, _, _), (toks, jenis, ubah) in zip(tugas, keluaran):
        teks[ci].append(" ".join(toks)); n_q += jenis == "q"; n_s += jenis == "s"; n_w += jenis == "w"; n_a += jenis == "a"; n_ubah += ubah; n_kosong += jenis == "kosong"
    logs(f"MBR+ROVER ({nproc} proses, {time.time()-t:.0f}s): poros Qwen {n_q} · sampel Omni {n_s} · Whisper {n_w} · omniASR {n_a} · kosong {n_kosong} dari {len(U)} unit; ROVER mengubah poros di {n_ubah}")
    final = [re.sub(r"\s+", " ", " ".join(t for t in teks[ci] if t)).strip() for ci in range(len(paths))]
    assert len(final) == len(names), "jumlah hipotesis != jumlah klip"
    def _write(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["audio_filename", "transcript"]); [w.writerow([n, t]) for n, t in zip(names, final)]
        return path
    try: out = _write(OUT)
    except PermissionError: out = _write(SRC / "submission.csv")
    log(f"wrote submission → {out}"); logs(f"rows {len(final)}")
    if DIAG:   # hanya utk uji k1 (main_v14_diag.py): salin keluaran tiap tahap ke folder submission agar rakitan bisa DIANALISIS ULANG offline
        import shutil
        for j in [JA, JW] + JQ + JD + [SRC / "tahap_qwen.json"]:
            if j.exists(): shutil.copy(str(j), str(out.parent / j.name)); log(f"[DIAG] salin {j.name} ({j.stat().st_size} B)")

if __name__ == "__main__":
    if STAGE == "omni": tahap_omni([wav_path(n) for n in names], SRC / "tahap_omni.json")
    elif STAGE == "qwen": tahap_qwen([wav_path(n) for n in names], SRC / "tahap_qwen.json")
    elif STAGE.startswith("qwen"): tahap_qwen_vllm([wav_path(n) for n in names], SRC / f"tahap_{STAGE}.json", int(STAGE[4:]))
    elif STAGE == "whisper": tahap_whisper([wav_path(n) for n in names], SRC / "tahap_whisper.json")
    elif STAGE.startswith("omniasr"): tahap_omniasr([wav_path(n) for n in names], SRC / f"tahap_{STAGE}.json", int(STAGE[7:] or 0))
    else: utama()
