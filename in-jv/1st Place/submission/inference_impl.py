"""[main_kolam3w = v23-A2, 27 Sep 2026 22:2x] = main_kolam3o + anggota ke-3 Whisper large-v3 ZERO-SHOT (faster-whisper CT2, assets/model_whisper; setelan = k1 0545: lang id, beam 1,
prompt campur) porsi 0,1, omniASR-7B-jv porsi 0,2 (eval-4 wj3: dev 0,1479 vs v22 0,1513; Δ galat non-ejaan C2 −0,31 · C5 −0,42). Whisper berjalan PARALEL di samping tahap Qwen (HF, bukan vLLM).
[main_kolam3o = v23-A, 27 Sep 2026] = main_kolam3t + anggota omniASR-LLM-7B v2 yang di-LoRA pada data Jawa inti B (port HF murni omni_hf.py; tahap D dari main_v14) berporsi 0,3 di ROVER
(eval 16ah: inti B N16 + Qwen 2×2 tag + 7B-jv 0,3 → WER dev 0,1505 vs v22 0,1513; salah-dengar Jawa −0,11 kedua fold). Bobot ROVER = rumus main_v14 (W = |Omni|/(1−P_Q−Σw_oa)).
[main_kolam3t = v22, 26 Sep 2026] = main_kolam3b + Qwen didekode per TAG (LIT_QTAGS, bawaan Indonesian,Javanese; uji tag 12qt/12qn: v17+V1 vs v15 jalur runtime non-id −0,225, P 0,887, kedua fold).
[asal main_kolam3b, 26 Sep 2026] KOLAM BENIH pra-registrasi (RENCANA-V2 00:06): inti B g+5 ∪ D g+5 ∪ E g+5 (resep sama, beda benih), P_Q 0,31 (= paket terkirim, tidak dikisi).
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
# 27 Sep v23-A: SATU inti (inti B) N16 = konfigurasi evaluator 128 G1v1 (0,1505); D/E dibuang. (k1 17k1A/17k1B gagal smoke: bawaan v22 "model:5,model_b:5,model_c:5" mencari model_b yang tak ada di zip.)
# KOLAM (24 Sep 2026, vB8 lulus evaluator 97: vs inti B −0,13, kedua fold negatif): beberapa model Omni dijalankan BERURUTAN (subproses terpisah →
# GPU bersih antar model); kandidat per unit = [g model-0] + s model-0 + [g model-1] + s model-1 (sama persis dgn 113_kisi_kolam.py). Format "dir:NSAMP,…".
OMNI = [(ASSETS / d.split(":")[0], int(d.split(":")[1])) for d in os.environ.get("LIT_OMNI", "model:16").split(",") if d]   # = layout zip v11 (assets/model = Omni gabungan s2); Qwen v10 ditambahkan sbg assets/model_qwen
M_QWEN = Path(os.environ.get("LIT_MODEL_QWEN", ASSETS / "model_qwen"))
# v13 (15 Sep 21:30): kandidat Qwen = GREEDY dari beberapa model yang dilatih BERBEDA (keragaman model > kedalaman beam; dev: v10+podcast greedy 0,1558 vs beam-16 1 model 0,1573)
QMODELS = [ASSETS / d for d in os.environ.get("LIT_QMODELS", "model_qwen,model_qwen_pod").split(",") if d]
# 26 Sep (v22): tiap model Qwen didekode per TAG BAHASA (urutan: model luar, tag dalam = urutan konfig_V1 evaluator); kandidat Qwen = model × tag.
QTAGS = [t for t in os.environ.get("LIT_QTAGS", "Indonesian,Javanese").split(",") if t]
# 27 Sep (v23-A): anggota omniASR (port omni_hf.py di akar zip): "dir:porsi,…"; bobot tiap kandidat = porsi·W (rumus main_v14). LID jav_Latn (lang_ids di omni_config.json).
OA_LIST = [(ASSETS / d.split(":")[0], float(d.split(":")[1])) for d in os.environ.get("LIT_OA", "model_omniasr7:0.2").split(",") if d]
# 27 Sep 22:2x (v23-A2): Whisper large-v3 zero-shot (faster-whisper 1.2.1 di image juri; DOKCEK kemas_v14) — setelan PERSIS hyp eval k1 0545 (lit_konfig 0545km): lang id · beam 1 · prompt campur.
P_W = float(os.environ.get("LIT_PW", "0.1")); M_WH = ASSETS / os.environ.get("LIT_WH_DIR", "model_whisper"); WH_LANG = os.environ.get("LIT_WH_LANG", "id"); WH_BEAM = int(os.environ.get("LIT_WH_BEAM", "1"))
WH_PROMPT = os.environ.get("LIT_WH_PROMPT", "Eh iya, jadi aku tuh kemarin pas pulang sekolah, terus ya gitu. Lha kowe piye? Iso ora? Nggak apa-apa, santai wae.") or None
if P_W > 0: assert (M_WH / "model.bin").exists(), f"aset Whisper hilang: {M_WH}"   # TANPA fallback
# 2 Okt 2026 (tuas WL/KW jv): Whisper KEDUA (large-v3 LoRA jv, CT2) sbg anggota OA berbobot sendiri, SETELAH model omniASR di kolam = urutan konfigurasi 128 (oa: o7jv, wl)
WH2 = [(ASSETS / d.split(":")[0], float(d.split(":")[1])) for d in os.environ.get("LIT_WH2", "model_whisper2:0.1").split(",") if d]
for _d, _w in WH2: assert (_d / "model.bin").exists(), f"aset Whisper-2 hilang: {_d}"   # TANPA fallback
OA_LANG = os.environ.get("LIT_OA_LANG", "jav_Latn"); OA_MAXNEW = int(os.environ.get("LIT_OA_MAXNEW", "0")); OA_BATCH = int(os.environ.get("LIT_OA_BATCH", "64"))   # 0 = adaptif min(1024, 60+24×detik); 28 Sep: batch 32→64 (A100 80 GB; 2.323 unit 32/batch ±930 dtk di k1 02A1k1a)
for _d, _w in OA_LIST: assert (_d / "omni_config.json").exists() and list(_d.glob("*.model")), f"aset omniASR hilang: {_d}"   # TANPA fallback
NSAMP = int(os.environ.get("LIT_NSAMP", "16")); TEMP = float(os.environ.get("LIT_TEMP", "0.7")); SEED_SAMP = int(os.environ.get("LIT_SEED", "14"))
# PORSI SUARA Qwen P_Q tetap (73_mbr_porsi + 72_ketahanan, 15 Sep): bobot kandidat Qwen = P_Q/(1−P_Q)·(jumlah kandidat Omni)/(jumlah kandidat Qwen).
# Bobot TETAP w=2 terbukti rapuh (N16 −0,75 tapi N8 +0,10/+0,18 vs v10); porsi 0,31 stabil lintas N 4–24 dan 2 benih (N8 0,1618/0,1628 · N16 0,1605 · N24 0,1605).
# 25 Sep vBC5: P_Q 0,25 = pemenang kisi3 (20260925T17k3, non-id 0,21538; aturan ≥0,10 vs 0,2) — juga lebih dekat ke 0,31 yg tervalidasi stabil
QBEAMS = int(os.environ.get("LIT_QBEAMS", "1")); QTOPK = int(os.environ.get("LIT_QTOPK", "1")); P_Q = float(os.environ.get("LIT_PQ", "0.25")); LP = float(os.environ.get("LIT_LP", "1.2"))
# 25 Sep (keputusan user "ok kita pakai no2"): MAXSEQ 32→64 = throughput Omni; setara dibuktikan k1 BANDING_ENV LIT_MAXSEQ=32
MAXSEQ = int(os.environ.get("LIT_MAXSEQ", "64")); CHUNK = int(os.environ.get("LIT_CHUNK", "64")); MAXNEW = int(os.environ.get("LIT_MAXNEW", "448")); MAXLEN = int(os.environ.get("LIT_MAXLEN", "8192"))
GPU_UTIL = float(os.environ.get("LIT_GPU_UTIL", "0.90")); QB = int(os.environ.get("LIT_QBATCH", "32" if QBEAMS <= 1 else ("8" if QBEAMS <= 8 else "4")))   # 28 Sep: greedy 16→32 (Qwen3-ASR-1.7B bf16; unit diurutkan panjang → padding kecil)
RUN = int(os.environ.get("LIT_RUN", "6")); CAP = float(os.environ.get("LIT_CAP", "4.0")); SEGMEN = float(os.environ.get("LIT_SEGMEN", "28"))
# ANGGARAN WAKTU (ketahanan tes privat, user 15 Sep): batas juri 2 jam TERMASUK unzip zip ±63 GB (terukur 408 dtk) + start kontainer. main.py memakai
# BUDGET detik sejak ia mulai (bawaan 6.000 = 100 mnt; sisa ±12 mnt cadangan). Tahap Omni jatah FRAC_OMNI, sisanya tahap Qwen. Bila proyeksi laju melewati
# tenggat, jumlah kandidat DITURUNKAN untuk sisa unit (Omni: NSAMP → minimal 4 → 0; Qwen: beam QBEAMS → 4 → 1) — DICETAK di log (bukan senyap):
# gagal waktu = submisi tanpa skor, jadi degradasi terukur lebih baik daripada kehabisan waktu. Kualitas terukur di dev: N8 0,1629 · N16 0,1597 · beam-4 0,1616.
# 28 Sep 06:xx (A2 ulang, "cari cara agar tidak gagal"): k1 A100 23A2k1a/02A1k1a = Omni N16 FP8 1.674 dtk · Qwen 0,41 dtk/unit-lintasan (batch 16 tak diurutkan) ·
# omniASR batch 32 ±930 · Whisper paralel memperlambat Qwen ke 0,55. Perbaikan: Qwen diurutkan panjang + batch 32 + model dimuat sekali (tag-luar tetap) + sdpa eksplisit;
# omniASR batch 64; Whisper BERURUTAN setelah omniASR dgn 4 pekerja (bukan paralel dgn Qwen); BUDGET 6.000→6.300 (wall terburuk 6.300+ROVER lebih ±100+unzip 470 = 6.870 < 7.200).
BUDGET = float(os.environ.get("LIT_BUDGET", "6450")); FRAC_OMNI = float(os.environ.get("LIT_FRAC_OMNI", "0.55"))   # 2 Okt 08:0x (Whisper-2): 6.300→6.450 — k1 04wsk1 skala: Whisper ZS 958 dtk, wh2 ±900 dtk; batas wh2 = BUDGET−RESERVE_ROVER 150 = 6.300 (cadangan ±200 dtk); main ≤ ±6.355 + start ±420 ≈ 6.775 < 7.200
WH_WORKERS = int(os.environ.get("LIT_WH_WORKERS", "4"))   # faster-whisper num_workers + jumlah thread transcribe (CT2 melepas GIL; keluaran identik dgn berurutan, greedy)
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

# ===== TAHAP B — Qwen3-ASR greedy, 1 kandidat per (model × tag) per unit (main.py v10 fase A) =====
# v22 (26 Sep): lintasan dijalankan TAG-LUAR — tag pertama (Indonesian) utk semua model dulu (= kandidat Qwen v17 persis), tag tambahan sesudahnya.
# Bila tenggat mendekat, lintasan berhenti LUNAK (hasil parsial disimpan, DICETAK) → yang terpotong hanya ekor lintasan tag tambahan, bukan kandidat v17.
# Keluaran per unit disusun urutan KANONIK model-luar/tag-dalam (= konfig_V1 evaluator 109), apa pun urutan jalannya.
def siapkan_fa2():
    """28 Sep: flash-attn dari wheel di assets, DISESUAIKAN image juri (Dockerfile runtime: nvidia/cuda:13.0.3-runtime-ubuntu22.04, Python ==3.12.*, torch cu130,
    venv uv TANPA pip, tanpa toolchain): wheel = zip → diekstrak dgn zipfile ke SRC/fa2_site (tanpa pip), lalu impor + uji kernel di GPU.
    Wheel yg dibawa: flash_attn-2.8.3+cu130torch2.11-cp312 (mjun0812 v0.9.4; manylinux_2_28, sm80 termasuk). einops (dibutuhkan flash_attn.bert_padding yg dipakai
    transformers) juga diekstrak bila ada wheel-nya di assets dan belum ada di image. Kembalikan attn_implementation yg dipakai; semua langkah DICETAK."""
    import importlib, importlib.util, zipfile, platform
    try:
        import torch
        tv = torch.__version__; py = platform.python_version(); log(f"[B] image: torch {tv} · python {py} · cuda {torch.version.cuda} · sm {torch.cuda.get_device_capability()}")
        tgt = SRC / "fa2_site"; tgt.mkdir(exist_ok=True)
        def ekstrak(pola, nama):
            if importlib.util.find_spec(nama) is not None: log(f"[B] {nama}: sudah ada di image"); return True
            whl = sorted(ASSETS.glob(pola))
            if not whl: log(f"[B] {nama}: tidak ada di image dan tidak ada wheel {pola} di assets"); return False
            t = time.time(); zipfile.ZipFile(whl[0]).extractall(tgt)
            if str(tgt) not in sys.path: sys.path.insert(0, str(tgt))
            importlib.invalidate_caches(); log(f"[B] {nama}: {whl[0].name} diekstrak ke {tgt.name} ({time.time()-t:.0f}s)"); return True
        if not ekstrak("flash_attn-*.whl", "flash_attn"): return "sdpa"
        ekstrak("einops-*.whl", "einops")
        w = [p.name for p in ASSETS.glob("flash_attn-*.whl")]
        if w and ("cp" + py.replace(".", "")[:3]) not in w[0]: log(f"[B] PERINGATAN: wheel {w[0]} vs python {py}")
        if w and ("torch" + ".".join(tv.split("+")[0].split(".")[:2])) not in w[0]: log(f"[B] PERINGATAN: wheel {w[0]} vs torch {tv}")
        import flash_attn
        from flash_attn import flash_attn_func
        from flash_attn.bert_padding import pad_input, unpad_input   # jalur yg dipakai transformers (butuh einops)
        q = torch.randn(1, 8, 4, 64, device="cuda", dtype=torch.bfloat16); flash_attn_func(q, q, q)   # uji kernel sungguhan (ABI/CUDA cocok), bukan sekadar impor
        log(f"[B] flash-attn {flash_attn.__version__} AKTIF (kernel diuji) → attn_implementation=flash_attention_2"); return "flash_attention_2"
    except Exception as e:
        log(f"[B] flash-attn TIDAK BISA dipakai: {type(e).__name__}: {str(e)[:200]} → sdpa (dicetak, bukan senyap)"); return "sdpa"

def tahap_qwen(paths, out_json):
    import torch
    from qwen_asr import Qwen3ASRModel
    U_asli = semua_unit(paths); deadline = float(os.environ.get("LIT_DEADLINE", "1e18")); P = {}   # (mi, ti) -> {unit: [teks]}
    # 28 Sep: unit DIURUTKAN dari yang terpanjang (padding batch kecil; OOM terdeteksi di awal). Keluaran dikunci per "ci:ui" → urutan jalan tak mengubah susunan.
    U = sorted(U_asli, key=lambda u: len(u[2]), reverse=True)
    def susun():
        return {f"{ci}:{ui}": [x for mi in range(len(QMODELS)) for ti in range(len(QTAGS)) for x in P.get((mi, ti), {}).get(f"{ci}:{ui}", [])] for ci, ui, _ in U_asli}
    urutan = [(ti, mi) for ti in range(len(QTAGS)) for mi in range(len(QMODELS))]; lengkap = 0; berhenti = False
    # 28 Sep: tiap model dimuat SEKALI dan dipakai utk semua tag (hemat 2 muatan ±100 dtk); urutan lintasan tetap tag-luar (degradasi memotong tag tambahan dulu).
    # ATENSI (aturan user: flash-attn 2 selalu; non-FA2 hanya bila mustahil, DICETAK): image juri tanpa flash-attn → wheel prebuilt dibawa di zip
    # (assets/flash_attn-*.whl, +cu130torch2.11-cp312) dan dipasang OFFLINE ke SRC/fa2_site saat tahap Qwen mulai; bila pemasangan/impor gagal → sdpa, dicetak.
    attn = siapkan_fa2()
    cache = {}
    def muat_qwen(mdir):
        nonlocal attn
        if mdir not in cache:
            t = time.time()
            try: w = Qwen3ASRModel.from_pretrained(str(mdir), dtype=torch.bfloat16, device_map="cuda", attn_implementation=attn)
            except Exception as e:   # kelas model tak mendukung FA2 di transformers image juri → muat ulang sdpa, DICETAK (bukan senyap; tanpa ini tahap Qwen mati = unit tanpa kandidat Qwen)
                if attn == "sdpa": raise
                log(f"[B] muat {mdir.name} dgn {attn} GAGAL: {type(e).__name__}: {str(e)[:160]} → ulang dgn sdpa"); attn = "sdpa"
                w = Qwen3ASRModel.from_pretrained(str(mdir), dtype=torch.bfloat16, device_map="cuda", attn_implementation=attn)
            w.model.eval(); cache[mdir] = w
            log(f"[B] {mdir.name} dimuat ({time.time()-t:.0f}s) attn={getattr(getattr(w.model, 'config', None), '_attn_implementation', '?')} (diminta {attn})")
        return cache[mdir]
    for li, (ti, mi) in enumerate(urutan):
        tag, mdir = QTAGS[ti], QMODELS[mi]; P[(mi, ti)] = hasil = {}
        t = time.time(); w = muat_qwen(mdir); model, proc = w.model, w.processor
        log(f"[B] lintasan {li+1}/{len(urutan)} {mdir.name}/{tag} mulai (batch {QB}, {len(U)} unit terurut panjang)")
        msgs = [{"role": "system", "content": ""}, {"role": "user", "content": [{"type": "audio", "audio": ""}]}]
        prompt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False) + f"language {tag}<asr_text>"
        def dekode(seqs, plen): return [x.replace("\n", " ").strip() for x in proc.batch_decode(seqs[:, plen:], skip_special_tokens=True, clean_up_tokenization_spaces=False)]
        beams = QBEAMS; t_mulai = time.time(); i_ukur = 0; t_blok = 0.0
        for i0 in range(0, len(U), QB):
            if time.time() + 2 * t_blok > deadline:   # berhenti LUNAK sebelum dibunuh tenggat keras → parsial utuh
                log(f"[B] DEGRADASI: tenggat — lintasan {mdir.name}/{tag} berhenti di {i0}/{len(U)} unit; lintasan tak jalan: {len(urutan) - li - 1}"); berhenti = True; break
            blok = U[i0:i0 + QB]; wavs = [y for _, _, y in blok]; tb = time.time()
            if beams > 1 and i0 - i_ukur >= 4 * QB:
                per_unit = (time.time() - t_mulai) / (i0 - i_ukur); sisa = deadline - time.time(); sisa_model = (len(urutan) - li - 1) * len(U) * per_unit
                if per_unit * (len(U) - i0) + sisa_model > sisa:
                    beams = 4 if beams > 4 else 1; t_mulai = time.time(); i_ukur = i0; log(f"[B] ANGGARAN: sisa {sisa:.0f}s → beam {beams}")
            inputs = proc(text=[prompt] * len(wavs), audio=wavs, return_tensors="pt", padding=True).to(model.device).to(model.dtype); plen = inputs["input_ids"].shape[1]
            k = min(QTOPK, beams)
            with torch.no_grad():
                g = model.generate(**inputs, max_new_tokens=MAXNEW, num_beams=beams, num_return_sequences=k, do_sample=False, length_penalty=LP) if beams > 1 else \
                    model.generate(**inputs, max_new_tokens=MAXNEW, do_sample=False)
            txt = dekode(g.sequences if hasattr(g, "sequences") else g, plen); assert len(txt) == len(wavs) * k, (len(txt), len(wavs), k)
            for j, (ci, ui, _) in enumerate(blok): hasil[f"{ci}:{ui}"] = txt[j * k:(j + 1) * k]
            t_blok = time.time() - tb
            if (i0 // QB) % 20 == 0: simpan_atomik(susun(), str(out_json) + ".parsial"); log(f"[B] {mdir.name}/{tag} {min(i0 + QB, len(U))}/{len(U)} unit ({(time.time()-t_mulai)/max(1, i0 + QB - i_ukur):.3f} dtk/unit)")
        simpan_atomik(susun(), str(out_json) + ".parsial")
        if berhenti: break
        lengkap += 1; log(f"[B] lintasan {mdir.name}/{tag} selesai ({time.time()-t:.0f}s)")
    del cache; torch.cuda.empty_cache()
    simpan_atomik(susun(), out_json); log(f"[B] selesai → {out_json} · lintasan lengkap {lengkap}/{len(urutan)}")

# ===== TAHAP C — Whisper large-v3 zero-shot (salinan tahap_whisper main_v14; per klip utuh, segmen dipetakan ke unit) =====
def tahap_whisper(paths, out_json, model=None):
    from faster_whisper import WhisperModel
    from concurrent.futures import ThreadPoolExecutor
    # 28 Sep: BERURUTAN setelah omniASR (bukan paralel dgn Qwen — di A100 paralel memperlambat Qwen 0,41→0,55 dtk/unit-lintasan), dipercepat dgn
    # WH_WORKERS thread × num_workers CT2 (melepas GIL). Tiap klip diproses PERSIS seperti sebelumnya (greedy, prompt sama) → keluaran identik, hanya urutan selesai berbeda.
    t = time.time(); m = WhisperModel(str(model or M_WH), device="cuda", compute_type="float16", num_workers=WH_WORKERS); log(f"[C] faster-whisper {Path(str(model or M_WH)).name} siap ({time.time()-t:.0f}s) pekerja {WH_WORKERS}")
    hasil = {}; deadline = float(os.environ.get("LIT_DEADLINE", "1e18")); t1 = time.time(); n_selesai = [0]; berhenti = [False]
    def satu(ci, p):
        if berhenti[0] or time.time() > deadline: berhenti[0] = True; return None
        segs_audio = segmen_klip(p); batas = []; acc = 0.0
        for y in segs_audio: acc += len(y) / 16000.0; batas.append(acc)
        teks = [[] for _ in segs_audio]
        segs, _ = m.transcribe(p, language=WH_LANG, beam_size=WH_BEAM, best_of=WH_BEAM, temperature=0.0, vad_filter=False, condition_on_previous_text=False, initial_prompt=WH_PROMPT)
        for sg in segs:
            mid = 0.5 * (sg.start + sg.end); ui = next((k for k, b in enumerate(batas) if mid < b), len(batas) - 1)
            t_ = sg.text.strip()
            if t_: teks[ui].append(t_)
        return ci, {f"{ci}:{ui}": " ".join(teks[ui]) for ui in range(len(segs_audio))}
    with ThreadPoolExecutor(max_workers=WH_WORKERS) as ex:
        for r in ex.map(lambda a: satu(*a), list(enumerate(paths))):
            if r is None: continue
            hasil.update(r[1]); n_selesai[0] += 1
            if n_selesai[0] % 100 == 0 or n_selesai[0] == len(paths): simpan_atomik(hasil, str(out_json) + ".parsial"); log(f"[C] whisper {n_selesai[0]}/{len(paths)} klip ({(time.time()-t1)/n_selesai[0]:.2f} dtk/klip)")
    if berhenti[0]: log(f"[C] DEGRADASI: tenggat lunak habis → {len(paths) - n_selesai[0]} klip tanpa kandidat Whisper ({n_selesai[0]}/{len(paths)} selesai)")
    simpan_atomik(hasil, out_json); log(f"[C] selesai → {out_json}")

# ===== TAHAP D — omniASR-LLM-7B-jv (port HF murni; salinan tahap_omniasr main_v14 dgn max_new adaptif 27 Sep) =====
def tahap_omniasr(paths, out_json, mi=0):
    import torch, sentencepiece as spm
    from omni_hf import muat, muat_int8
    M_OA = OA_LIST[mi][0]; _cfg8 = json.load(open(M_OA / "omni_config.json", encoding="utf-8")).get("int8", False)
    t = time.time(); m = (muat_int8 if _cfg8 else muat)(str(M_OA), device="cuda", dtype=torch.bfloat16); sp = spm.SentencePieceProcessor(model_file=str(next(M_OA.glob("*.model"))))
    assert sp.get_piece_size() == m.cfg["vocab"], (sp.get_piece_size(), m.cfg["vocab"]); lid = m.cfg["lang_ids"][OA_LANG]; log(f"[D{mi}] omniASR {M_OA.name} siap ({time.time()-t:.0f}s) lang {OA_LANG} int8={_cfg8}")
    U = semua_unit(paths); hasil = {}; deadline = float(os.environ.get("LIT_DEADLINE", "1e18")); t1 = time.time()
    urut = sorted(range(len(U)), key=lambda j: len(U[j][2]))
    for b0 in range(0, len(urut), OA_BATCH):
        if time.time() > deadline: log(f"[D{mi}] DEGRADASI: tenggat lunak habis → sisa unit tanpa kandidat omniASR ({b0}/{len(U)})"); break
        blok = urut[b0:b0 + OA_BATCH]; mx = OA_MAXNEW or min(1024, int(60 + 24 * max(len(U[j][2]) for j in blok) / 16000))
        TT = m.transcribe_batch([torch.from_numpy(np.ascontiguousarray(U[j][2])) for j in blok], lid, max_new=mx)
        for j, toks in zip(blok, TT): hasil[f"{U[j][0]}:{U[j][1]}"] = sp.decode(toks).strip()
        simpan_atomik(hasil, str(out_json) + ".parsial")
        if (b0 // OA_BATCH) % 10 == 0: log(f"[D{mi}] omniASR {min(b0 + OA_BATCH, len(U))}/{len(U)} unit ({time.time()-t1:.0f} dtk)")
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
POROS = os.environ.get("LIT_POROS", "mbr")   # 28 Sep 12:xx (uji "tuas ke 0,19"; audit 133: oracle sampel Omni −1,6): "mbr" = bawaan (jarak berbobot ke SEMUA kandidat);
# "lintas" = poros dipilih dari jarak ke kandidat KELUARGA LAIN saja (Qwen/omniASR/Whisper) — kelas "keluarga lain sbg pemilih" (v9 −1,21), bukan pemilih pintar;
# "campur:α" = jarak ke sesama Omni dikali α (mis. campur:0.3). Tanpa kandidat keluarga lain → mbr. Voting ROVER tak berubah.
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

RESERVE_ROVER = float(os.environ.get("LIT_RESERVE_ROVER", "150"))   # 2 Okt 07:4x (Whisper-2): 500→150 — MBR+ROVER nyata 38 dtk @2.323 unit (k1 Q 11Qk1 skala); cadangan 500 memotong tahap wh2 ±350 dtk (k1 04wsk1)
RESERVE_OA = float(os.environ.get("LIT_RESERVE_OA", "800"))   # 28 Sep: 450→800 — A100 batch 32 butuh ±930 dtk (k1 02A1k1a), batch 64 ditaksir ±600 + muat   # 27 Sep: jatah tahap D per model omniASR (skala 2.118 klip)   # dtk dicadangkan utk MBR+ROVER+tulis (VPS 1 inti: 2.118 klip ≈ 10 mnt; k1Q H100 30 proses 19 dtk).
RESERVE_WH = float(os.environ.get("LIT_RESERVE_WH", "450"))   # 28 Sep: jatah tahap Whisper berurutan (4 pekerja; taksiran 2.118 klip ±0,2 dtk/klip + muat)
# v22: 900→500 = +400 dtk utk 4 lintasan Qwen; walau ROVER 1 inti (±600 dtk) selesai ±T0+6.100, + unzip/start ±470 < 7.200.
GRACE_OMNI = float(os.environ.get("LIT_GRACE_OMNI", "300"))
def gabung_unit(arg):
    omni_txt, qwen_txt, oa_txt, wh_txt = arg
    om = [kata(x) for x in omni_txt]; bq = [t for t in (kata(x) for x in qwen_txt) if t]
    bw = [t for t in (kata(x) for x in wh_txt) if t] if P_W > 0 else []
    ba = [([t for t in (kata(x),) if t], float(w)) for x, (_, w) in zip(oa_txt, OA_LIST + WH2)] if (OA_LIST or WH2) else []   # per model omniASR: (kandidat, porsi) — = main_v14
    if not om and not bq and not bw and not any(g for g, _ in ba): return [], "kosong", False
    if not om:
        src_ = bq or bw or next((g for g, _ in ba if g), [])
        om, rest = src_[:1], src_[1:]; del src_[:]; src_.extend(rest)
    pw = P_W if bw else 0.0; pa_ = [(g, w) for g, w in ba if g]
    W = len(om) / (1 - P_Q - pw - sum(w for _, w in pa_))   # rumus main_v14: Omni tiap kandidat 1 → Qwen P_Q·W, Whisper P_W·W, tiap omniASR w·W
    wt = [1.0] * len(om) + ([P_Q * W / len(bq)] * len(bq) if bq else []) + ([pw * W / len(bw)] * len(bw) if bw else []); pool = om + bq + bw
    for g, w in pa_: wt += [w * W / len(g)] * len(g); pool += g
    if len(pool) == 1: return pool[0], ("q" if not omni_txt else "g"), False
    toks, best = rover(pool, wt, len(om))
    return toks, ("q" if best >= len(om) else ("s" if best > 0 else "g")), toks != pool[best]

def utama():
    paths = [wav_path(n) for n in names]; log(f"clips: {len(names)} | smoke={IS_SMOKE} | nsamp={NSAMP} qwen={[q.name for q in QMODELS]} qbeams={QBEAMS} topk={QTOPK} porsi_qwen={P_Q} margin={MARGIN} budget={BUDGET}s")
    U = semua_unit(paths); log(f"units: {len(U)} dari {len(paths)} klip (segmen ≤{SEGMEN}s)")
    import subprocess
    JAS = [SRC / f"tahap_omni{k}.json" for k in range(len(OMNI))]; JB = SRC / "tahap_qwen.json"
    JD = [SRC / f"tahap_omniasr{mi}.json" for mi in range(len(OA_LIST))]
    JW = SRC / "tahap_whisper.json"; wh_proc = None; t_wh = 0.0
    JW2 = [SRC / f"tahap_whisper2_{i}.json" for i in range(len(WH2))]; RW2 = RESERVE_WH * len(WH2)
    # TENGGAT KERAS (16 Sep, ketahanan runtime): tiap tahap subproses dgn timeout; bila habis → subproses dihentikan, hasil PARSIAL (.parsial, ditulis atomik) dipakai.
    # Unit tanpa kandidat Omni → kandidat Qwen saja; tanpa keduanya → string kosong. Semua degradasi DICETAK (bukan senyap): gagal waktu = submisi tanpa skor.
    batas = {f"omni{k}": T0 + BUDGET * FRAC_OMNI * (k + 1) / len(OMNI) for k in range(len(OMNI))}
    RW = RESERVE_WH if P_W > 0 else 0.0   # 28 Sep: Whisper = tahap BERURUTAN terakhir sebelum ROVER (bukan paralel)
    batas["qwen"] = T0 + BUDGET - RESERVE_ROVER - RW - RW2 - RESERVE_OA * len(OA_LIST)   # sisakan jatah tahap D (omniASR) dan C (Whisper)
    for mi in range(len(OA_LIST)): batas[f"oa{mi}"] = T0 + BUDGET - RESERVE_ROVER - RW - RW2 - RESERVE_OA * (len(OA_LIST) - mi - 1)
    batas["whisper"] = T0 + BUDGET - RESERVE_ROVER - RW2
    for i in range(len(WH2)): batas[f"wh2_{i}"] = T0 + BUDGET - RESERVE_ROVER - RESERVE_WH * (len(WH2) - i - 1)
    rakit_proc = {}
    for _k, (_d, _a, _j) in OMNI_DELTA.items():   # rakit di latar (CPU) selagi GPU menjalankan Omni model-0
        if (_j / "config.json").exists(): continue
        import multiprocessing as _mp
        def _rk(d=_d, a=_a, j=_j):
            sys.path.insert(0, str(SRC)); import lib_selisih; lib_selisih.rakit(str(d), str(a), str(j), nproc=4, cek_sha=False, log=lambda *x: None)
        rakit_proc[_k] = _mp.get_context("fork").Process(target=_rk); rakit_proc[_k].start(); log(f"[rakit{_k}] mulai (latar)")
    # 28 Sep: urutan tahap omni → qwen → oa → whisper (BERURUTAN; v23-A2 lama menjalankan Whisper paralel dgn Qwen → di A100 Qwen melambat 34 %, k1 23A2k1a gagal)
    for stage, jf in [(f"omni{k}", JAS[k]) for k in range(len(OMNI))] + [("qwen", JB)] + [(f"oa{mi}", JD[mi]) for mi in range(len(OA_LIST))] + ([("whisper", JW)] if P_W > 0 else []) + [(f"wh2_{i}", JW2[i]) for i in range(len(WH2))]:   # nama tahap "oa" (BUKAN "omniasr": awalan "omni" bentrok dgn cek int(stage[4:]) — k1 17k1A gagal smoke)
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
    if P_W > 0: log(f"[whisper] berkas {'ada' if JW.exists() else 'TIDAK ADA'} (tahap berurutan)")
    AS = [json.load(open(j, encoding="utf-8")) if j.exists() else {} for j in JAS]; A = {}
    for k0 in sorted(set().union(*AS)):   # gabung kolam: model pertama yang punya unit = primer (g); model lain menyumbang g+s (degradasi satu model ≠ unit tanpa Omni)
        ada = [a[k0] for a in AS if k0 in a]
        A[k0] = {"g": ada[0]["g"], "s": list(ada[0]["s"]) + [x for e in ada[1:] for x in [e["g"]] + list(e["s"])]}
    B = json.load(open(JB, encoding="utf-8")) if JB.exists() else {}
    DD = [json.load(open(j, encoding="utf-8")) if j.exists() else {} for j in JD + JW2]   # 2 Okt: Whisper-2 = anggota OA terakhir (urutan OA_LIST + WH2)
    for i, j in enumerate(JW2): log(f"[wh2_{i}] berkas {'ada' if j.exists() else 'TIDAK ADA'} (tahap berurutan)")
    WH = json.load(open(JW, encoding="utf-8")) if (P_W > 0 and JW.exists()) else {}
    tugas = []; n_tanpa_omni = n_tanpa_qwen = n_tanpa_oa = n_tanpa_wh = 0
    for ci, ui, y in U:
        k = f"{ci}:{ui}"; a = A.get(k); bq = B.get(k, []); oa = [d.get(k, "") for d in DD]; wh = [WH[k]] if WH.get(k) else []
        n_tanpa_omni += a is None; n_tanpa_qwen += not bq; n_tanpa_oa += not any(oa); n_tanpa_wh += not wh
        tugas.append((ci, ([a["g"]] + a["s"]) if a else [], bq, oa, wh))
    log(f"kandidat: unit tanpa Omni {n_tanpa_omni} · tanpa Qwen {n_tanpa_qwen} · tanpa omniASR {n_tanpa_oa} · tanpa Whisper {n_tanpa_wh} dari {len(U)}")
    import multiprocessing as mp
    t = time.time(); nproc = max(1, min(32, (os.cpu_count() or 2)))
    with mp.get_context("fork").Pool(nproc) as pool:   # proses utama tak pernah menyentuh CUDA → fork aman; tiap unit independen
        keluaran = pool.map(gabung_unit, [(o, q, oa, wh) for _, o, q, oa, wh in tugas], chunksize=8)
    teks = [[] for _ in paths]; n_q = n_s = n_ubah = n_kosong = 0
    for (ci, _, _, _, _), (toks, jenis, ubah) in zip(tugas, keluaran):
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
    elif STAGE.startswith("oa"): _mi = int(STAGE[2:]); tahap_omniasr([wav_path(n) for n in names], SRC / f"tahap_omniasr{_mi}.json", _mi)
    elif STAGE == "whisper": tahap_whisper([wav_path(n) for n in names], SRC / "tahap_whisper.json")
    elif STAGE.startswith("wh2_"): _i = int(STAGE[4:]); tahap_whisper([wav_path(n) for n in names], SRC / f"tahap_whisper2_{_i}.json", model=WH2[_i][0])
    else: utama()
