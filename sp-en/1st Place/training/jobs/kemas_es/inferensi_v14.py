"""Lost in Transcription — track Spanyol-Inggris. v14 (29 Sep 2026) = v13 PERSIS + keluarga ke-5 Phi-4-multimodal (microsoft, MIT; kelas native
transformers, revisi HF PR #70) dgn speech-LoRA + ENCODER AUDIO di-FT di Bangor non-VAL + DS-3 (phi4ft_es 0820p4b r2 langkah 660; sendiri dev 10,57 · r1 15,00 · ZS 45,41). Phi-4 di SEMUA klip
(klip >30 dtk dipotong 28 dtk dgn pemotong paket), teks → ringkas_loop → penjaga FRASA (n-gram 2..8 berulang ≥4× → 1) = evaluator pra-daftar 12; bobot LIT_W5,
keluarga lain ×(1−LIT_W5). Aset bf16 besar (VibeVoice, ckpt_r2, Phi-4) dikirim terkompres TANPA RUGI (pak16.py: bidang-byte + lzma, sha256 bit-identik)
dan dibuka di awal (subproses tanpa CUDA) SEBELUM ckpt_r2ft dirakit dari selisih. Riwayat v13 (28 Sep 2026) = v12 PERSIS + keluarga ke-4 Parakeet-TDT-0.6b-v3 FT (resep r1, langkah 500;
jalur tanpa NeMo parakeet_rt.py, dibuktikan setara di kolam: hyp runtime dev −0,24 = NeMo −0,22) HANYA utk klip ≤ LIT_PK_MAKS (60) dtk; klip >30 dtk
dipotong 28 dtk. Bobot keluarga: Parakeet 0,12, lainnya ×0,88; klip >60 dtk / Parakeet kosong = bobot v12 PERSIS. Evaluator setara paket (pra-daftar 9,
INFO varian biasa): dev 7,79 → 7,53 (A −0,27 · B −0,25; CI [−0,50, −0,06]) · k4 −0,01 · k8/k18 identik v12. Riwayat v8c (22 Sep 2026): v7 + FTSEG (anggota slot r2ft dipotong 12 dtk di klip > 60 dtk)
+ peringkas loop per potongan (v8c, lihat CAMPUR/jaga_unit). Logika paket (harness/evaluator_v8.py, gerbang pra-daftar lolos di KEDUA lengan):
klip ±108 dtk v7 9,77 -> 9,23 (A -0,48 · B -0,62) · klip ±230 dtk v7 10,57 -> 9,36 (A -1,39 · B -0,96; r3ft utuh ambruk 45,7 di 4 mnt).
Klip <= 60 dtk: jalur ft = v7 (utuh); peringkas hanya menyentuh run >= 6 kata identik di klip berpotongan. Riwayat v7 (22 Sep): kode = v6 persis; INTI diganti: slot assets/ckpt_r2 = r3
(r2 + jendela Bangor 15–40 dtk, 48 sesi non-VAL) dan assets/ckpt_r2ft = r3ft (r3 + SFT devset penuh, resep r2ft). Gerbang pra-daftar lengan AUDIO
panjang (harness/evaluator_audio8.py, 36 klip ±108 dtk, r2ft/r3ft dilatih tanpa penutur uji): v6 10,42 -> v7 9,77 (-0,65; A -0,98 · B -0,16).
Riwayat v6 (21 Sep): v5 + VibeVoice-ASR 9B ZS sbg keluarga ketiga (bobot Qwen 0,65 / Whisper 0,25 / VibeVoice 0,10),
lima lintasan Qwen bernilai rendah dibuang demi waktu (lihat RENCANA). Riwayat v5: kolam v4b + Whisper large-v3 (lv3 lang=es & auto)
digabung ROVER kata berbobot KELUARGA (Qwen 0,75 dibagi rata antar 28 anggota Qwen · Whisper 0,25 dibagi 2; margin 0, T_INS 0,5; poros MBR).
Terukur di evaluator lipat setara paket (r2ft dilatih TANPA penutur uji, harness/evaluator_lipat.py, 21 Sep): v4b 9,39 -> v5 8,87
(-0,52; ambang pra-daftar -0,48; kedua penutur membaik). MBR v4b tetap dihitung sebagai CADANGAN bila ROVER melewati tenggat.
Dijalankan oleh main.py (pembungkus log aman: stdout/stderr dibisukan di platform); log() di sini hanya terlihat pada uji devset lokal.
Riwayat v3/v4b (beam-8 + MBR + segmentasi): lihat git log berkas ini (dulu kemas/main.py).
Runtime: Python 3.12, torch 2.11+cu130, transformers 4.57.6, qwen-asr 0.0.6, 1xA100 80GB, <=2 jam, tanpa jaringan."""
import csv, os, subprocess, sys, time
from pathlib import Path
import numpy as np, torch, librosa, soundfile as sf
sys.path.insert(0, str(Path(__file__).resolve().parent)); from lit_es import rakit_1, pasca, mbr_pilih_1, rover_kel_args, rover_kel3_args, rover_kel_n_args, ringkas_loop

ROOT = Path("/code_execution"); DATA = ROOT / "data"; SRC = Path(__file__).resolve().parent; OUT = ROOT / "submission" / "submission.csv"
ASSETS = SRC / "assets"; IS_SMOKE = os.environ.get("LOST_IN_TRANSCRIPTION_IS_SMOKE", "0") == "1"; T0 = time.time()
BUDGET = float(os.environ.get("LIT_BUDGET_MIN", "115")) * 60; CADANGAN = 14 * 60   # 12 Sep: diukur di A100 + log submisi v2 (klip UJI 1,70x lebih mahal/klip drpd klip dev)
# tempo 1,10 DIBUANG utk r2ft: diukur 12 Sep, 3 tempo (0,90/0,95/1,05) = 4 tempo (0,0903 identik) -> hemat 1 lintasan (9,8 mnt di 592 klip)
TEMPO = ["0.90", "0.95", "1.05"]; TEMPO_R2 = ["0.90", "0.95", "1.05", "1.10"]; BATCH = 16; BATCH_BEAM = 8; MAXNEW = 1024; BEAMS = 8
def log(*a): print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)
def sisa(): return BUDGET - CADANGAN - (time.time() - T0)
# v10k (25 Sep): ckpt_r1 (tak dijalankan sejak v6) & base (hanya zs_none) OPSIONAL demi zip lebih kecil — tanpa keduanya: zs_none dilewati.
for d in ("ckpt_r2ft", "ckpt_r2"): assert (ASSETS / d / "config.json").exists(), f"aset hilang: {ASSETS / d}"
# v14 (29 Sep): aset terkompres pak16 (assets/pak16/<jalur relatif>/{meta.json,blob}) → dibuka ke assets/<jalur relatif>, dir pak dihapus per berkas (disk bersih ±10 GB)
if (ASSETS / "pak16").is_dir():
    _t = time.time()
    _r = subprocess.run([sys.executable, str(SRC / "pak16.py"), "buka_semua", str(ASSETS)], capture_output=True, text=True)
    if _r.returncode != 0: raise SystemExit(f"buka pak16 GAGAL rc={_r.returncode}: {(_r.stdout + _r.stderr)[-300:]}")
    log(f"aset pak16 dibuka ({time.time()-_t:.0f}s): {_r.stdout.strip().splitlines()[-1][-120:] if _r.stdout.strip() else ''}")
# v13 (28 Sep): ckpt_r2ft/model.safetensors dikirim sbg SELISIH 16-bit thd ckpt_r2 (selisih16.py; 4,08 → 0,63 GB, uji rakit bit-identik 7–11 dtk)
#   ⇒ dirakit ULANG di sini, di SUBPROSES (tanpa sentuhan CUDA), SEBELUM model apa pun dimuat; sha256 dicek oleh selisih16 (beda ⇒ berhenti keras).
_R2FT = ASSETS / "ckpt_r2ft" / "model.safetensors"; _DELTA = ASSETS / "ckpt_r2ft_delta"
if (_DELTA / "manifest.json").exists() and not _R2FT.exists():
    _t = time.time(); _tmp = _R2FT.with_suffix(".rakit")
    _r = subprocess.run([sys.executable, str(SRC / "selisih16.py"), "rakit", str(ASSETS / "ckpt_r2" / "model.safetensors"), str(_DELTA), str(_tmp)], capture_output=True, text=True)
    if _r.returncode != 0 or not _tmp.exists(): raise SystemExit(f"rakit ckpt_r2ft GAGAL rc={_r.returncode}: {(_r.stdout + _r.stderr)[-300:]}")
    os.replace(_tmp, _R2FT); log(f"ckpt_r2ft dirakit dari selisih ({time.time()-_t:.0f}s): {_r.stdout.strip()[-120:]}")
ADA_BASE = (ASSETS / "base" / "config.json").exists()
ADA_WHISPER = (ASSETS / "whisper_lv3" / "model.bin").exists()
ADA_VV = (ASSETS / "vibevoice_asr" / "config.json").exists() and (ASSETS / "qwen25_tok" / "tokenizer.json").exists() and (SRC / "vv_kode" / "vibevoice").is_dir()   # v6   # v4: aset OPSIONAL; bila tak ada, lintasan Whisper tidak dijadwalkan
# v9 (24 Sep): Omni-30B lengan B FP8 = keluarga ke-4 (aset OPSIONAL; tanpa aset → perilaku v8c persis)
ADA_OMNI = (ASSETS / "omni_fp8" / "config.json").exists() and (SRC / "tahap_omni.py").exists()
ADA_PARAKEET = (ASSETS / "parakeet_ft" / "meta.json").exists() and (SRC / "parakeet_rt.py").exists()   # v13
PK_MAKS = float(os.environ.get("LIT_PK_MAKS", "60"))   # v13: Parakeet hanya klip ≤ PK_MAKS dtk (pra-daftar 9)
ADA_PHI4 = (ASSETS / "phi4" / "config.json").exists() and (ASSETS / "phi4" / "adapter" / "adapter_config.json").exists()   # v14
W5 = float(os.environ.get("LIT_W5", "0.10"))   # v14: bobot keluarga Phi-4 (pra-daftar kemas: rerata pilihan silang lipatan vonis 12)
fmt = DATA / "submission_format.csv"; meta = DATA / "test_metadata.csv"
names = [r["audio_filename"] for r in csv.DictReader(open(fmt if fmt.exists() else meta, encoding="utf-8"))]
log(f"mulai | smoke={IS_SMOKE} | cuda={torch.cuda.is_available()} | budget={BUDGET/60:.0f} mnt")
assert torch.cuda.is_available(), "CUDA tidak tersedia"

WAV = SRC / "wav16"; WAV.mkdir(exist_ok=True)
def wav_path(n):   # skip-done/resume: wav yang sudah ada tidak dibuat ulang
    p = WAV / (n + ".wav")
    if not p.exists():
        y, _ = librosa.load(str(DATA / "clips" / n), sr=16000, mono=True); sf.write(str(p), y.astype(np.float32), 16000)
    return p
paths = [wav_path(n) for n in names]; log("audio siap")

# ==== PENYEGMENTASIAN (v4) ====
# SEBAB (terukur 16 Sep, audio & kata identik): model kita rusak pada klip panjang — r2 per-ujaran 0,2360 vs per-segmen 22 dtk 0,3391
# (+10,3 poin); potong di batas ujaran lalu gabung 0,2302 (potensi 10,9 poin). Dev kita 12,9 dtk; halaman panitia: klip uji 1 dtk s/d hampir 4 mnt.
# Pakai split_audio_into_chunks DARI paket qwen_asr (ada di runtime juri): potong di jendela ±5 dtk pada bingkai paling sunyi, tanpa tumpang-tindih.
SEGMEN = float(os.environ.get("LIT_SEGMEN", "12"))   # 0 = matikan penyegmentasian
SEG_DIR = SRC / "seg16"; SEG_DIR.mkdir(exist_ok=True)
def _potong(y, sr):
    try:
        from qwen_asr.inference.utils import split_audio_into_chunks
        return [c for c, _ in split_audio_into_chunks(y, sr, max_chunk_sec=SEGMEN)]
    except Exception as e:   # cadangan: logika sama, ditulis sendiri (dicatat, bukan senyap)
        log(f"  split_audio_into_chunks tak tersedia ({type(e).__name__}) -> pakai cadangan lokal")
        out = []; i = 0; n = len(y); hop = int(0.02 * sr)
        while n - i > SEGMEN * sr:
            target = i + int(SEGMEN * sr)
            lo = max(i + int(0.5 * sr), target - 5 * sr); hi = min(n - hop, target + 5 * sr)
            best, be = lo, None
            for k in range(lo, max(lo + 1, hi), hop):
                e2 = float(np.mean(y[k:k + hop] ** 2))
                if be is None or e2 < be: be, best = e2, k
            if best <= i: best = min(target, n)
            out.append(y[i:best]); i = best
        out.append(y[i:]); return out
NCHUNK = [1] * len(names); SEG = []; CUTS = [None] * len(names)
if SEGMEN > 0:
    for i, (nm, p) in enumerate(zip(names, paths)):
        y, sr = sf.read(str(p), dtype="float32"); assert sr == 16000
        if y.ndim > 1: y = y.mean(axis=1)
        # posisi potong dihitung dari implementasi paket (non-overlap, merekonstruksi audio persis), supaya
        # berkas TEMPO bisa dipotong di titik yang SAMA (diskalakan 1/atempo), bukan dibagi rata.
        try:
            from qwen_asr.inference.utils import split_audio_into_chunks as _sac
            _b = [c for c, _ in _sac(y, sr, max_chunk_sec=SEGMEN)]
        except Exception:
            _b = _potong(y, sr)
        pos = 0; cut = []
        for b in _b[:-1]: pos += len(b); cut.append(pos)
        CUTS[i] = cut
        bagi = _b
        NCHUNK[i] = len(bagi)
        for j, b in enumerate(bagi):
            q = SEG_DIR / f"{i:04d}_{j:02d}.wav"
            if not q.exists() or sf.info(str(q)).frames != len(b): sf.write(str(q), b.astype(np.float32), 16000)
            SEG.append(str(q))
    log(f"segmentasi aktif (potong <={SEGMEN:.0f} dtk)")
else:
    SEG = [str(p) for p in paths]; log("segmentasi DIMATIKAN (LIT_SEGMEN=0)")
WHOLE = [str(p) for p in paths]; NCHUNK_UTUH = [1] * len(names)
def gabung(flat, nchunk=None):
    """ratakan hasil per-unit -> per-klip (unit satu klip berurutan)."""
    out = []; k = 0; nc = nchunk or (NCHUNK if SEGMEN > 0 else NCHUNK_UTUH)
    for i in range(len(names)):
        n = nc[i]
        out.append(" ".join(t for t in flat[k:k + n] if t).strip()); k += n
    assert k == len(flat), (k, len(flat))
    return out
# 16 Sep — PENJAGA DURASI (terukur di proxy 396 segmen, median 22,1 dtk, 8 sesi lintas-penutur lepas-penutur):
#   beam-8 KEHILANGAN AKAL di ~7% klip: mengarang keluaran panjang fasih sampai menyentuh MAXNEW (rasio kata 1,7-2,2x ref),
#   WER mentah >1,0. Sifatnya BUKAN panjang (laju melar rata di semua sepertiga durasi) dan BUKAN artefak sambungan
#   (24 dari 28 klip kacau sejak kata pertama). Dgn penjaga ini beam kembali jadi sistem terbaik: r2 0,3793->0,3607 ·
#   r2ft 0,4022->0,3791. Di devset penjaga ini membuang 0 dari 5.425 kandidat (0,00%) -> gratis secara in-domain.
#   Ambang 4 kata/detik aman: laju referensi dev median 2,20 (p90 2,94) · proxy 3,03 kata/detik.
DUR = [sf.info(str(p)).frames / 16000.0 for p in paths]
JAGA_AMBANG = 4.0; JAGA_MIN = 12
def lolos_jaga(t, i): return len(t.split()) <= max(JAGA_MIN, JAGA_AMBANG * DUR[i])
# v8 (22 Sep) FTSEG: anggota r2ft-slot (greedy + beam) memakai potongan 12 dtk HANYA utk klip > LIT_FTSEG dtk (dev: 0 klip > 60 dtk → perilaku
#   dev = v7). Lengan audio panjang (harness/evaluator_ftseg.py, 36 klip 86–159 dtk): v7 9,77 → 9,22 (A −0,48 · B −0,65), gerbang pra-daftar lolos.
FT_SEG_AMBANG = float(os.environ.get("LIT_FTSEG", "60"))
_OFF = [0]
for _n in NCHUNK: _OFF.append(_OFF[-1] + _n)
CAMPUR, NCHUNK_CAMPUR = [], []
for i in range(len(names)):
    if SEGMEN > 0 and FT_SEG_AMBANG > 0 and DUR[i] > FT_SEG_AMBANG and NCHUNK[i] > 1:
        CAMPUR += SEG[_OFF[i]:_OFF[i + 1]]; NCHUNK_CAMPUR.append(NCHUNK[i])
    else:
        CAMPUR.append(WHOLE[i]); NCHUNK_CAMPUR.append(1)
# v8c PERINGKAS LOOP PER POTONGAN (22 Sep 22:30): di lengan panjang 1 potongan beam mengulang satu kata 510×. Penjaga v8 (kosongkan kandidat > 4 kata/dtk
#   per potongan) MERUGIKAN di lengan ±4 mnt (+0,34: mengosongkan ucapan cepat yg sah) → diganti: hanya run ≥6 kata identik berurutan diringkas jadi 1,
#   TANPA mengosongkan. Hanya klip yang benar-benar dipotong (nchunk > 1); klip utuh tetap disaring lolos_jaga di rakitan.
def jaga_unit(hasil, ps, nchunk, tag):
    nc = nchunk or (NCHUNK if SEGMEN > 0 else NCHUNK_UTUH); u = 0; ringkas = 0
    for n in nc:
        if n > 1:
            for k in range(u, u + n):
                for r in range(len(hasil)):
                    w = hasil[r][k].split(); o = []; a = 0
                    while a < len(w):
                        b = a
                        while b < len(w) and w[b].lower() == w[a].lower(): b += 1
                        if b - a >= 6: o.append(w[a]); ringkas += 1
                        else: o += w[a:b]
                        a = b
                    hasil[r][k] = " ".join(o)
        u += n
    assert u == len(ps), (u, len(ps))
    if ringkas: log(f"peringkas loop {tag}: {ringkas} run diringkas")
    return hasil
def tempo_dir(t):
    d = SRC / f"wav16_t{t}"; d.mkdir(exist_ok=True)
    for p in paths:
        q = d / p.name   # skip-done: varian tempo yang sudah ada dilewati
        if not q.exists(): subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(p), "-filter:a", f"atempo={t}", str(q)], check=True)
    return d
def tempo_unit(t):
    """berkas tempo dipotong dgn fungsi yang SAMA; jumlah potongan dipaksa sama dgn aslinya (ffmpeg -f segment tak dipakai)."""
    d = tempo_dir(t); dd = SRC / f"seg16_t{t}"; dd.mkdir(exist_ok=True); keluar = []
    for i, nm in enumerate(names):
        y, sr = sf.read(str(d / (nm + ".wav")), dtype="float32"); assert sr == 16000
        if y.ndim > 1: y = y.mean(axis=1)
        cut = CUTS[i] or []
        if not cut: bagi = [y]
        else:   # potong di titik yang SAMA dgn aslinya, diskalakan 1/atempo (durasi jadi 1/t)
            skala = 1.0 / float(t); titik = [max(1, min(len(y) - 1, int(c * skala))) for c in cut]
            bagi = []; prev = 0
            for q in titik: bagi.append(y[prev:q]); prev = q
            bagi.append(y[prev:])
        for j, b in enumerate(bagi):
            q = dd / f"{i:04d}_{j:02d}.wav"
            if not q.exists(): sf.write(str(q), b.astype(np.float32), 16000)
            keluar.append(str(q))
    return keluar

from qwen_asr import Qwen3ASRModel
import transformers; transformers.logging.set_verbosity_error()   # 11 Sep: peringatan pad_token_id tiap batch memenuhi batas log 500 baris situs
MUAT = {}
def muat(nama):
    """Satu model hidup pada satu waktu (A100 80G cukup, tapi hemat = aman)."""
    if nama in MUAT: return MUAT[nama]
    for k in list(MUAT): del MUAT[k]
    torch.cuda.empty_cache(); t = time.time()
    m = Qwen3ASRModel.from_pretrained(str(ASSETS / nama), max_inference_batch_size=BATCH, dtype=torch.bfloat16, device_map="cuda")
    gc = getattr(getattr(m, "model", None), "generation_config", None)
    if gc is not None:
        if getattr(gc, "pad_token_id", None) is None and getattr(gc, "eos_token_id", None) is not None:
            gc.pad_token_id = gc.eos_token_id if isinstance(gc.eos_token_id, int) else gc.eos_token_id[0]
        gc.max_new_tokens = MAXNEW
    if hasattr(m, "max_new_tokens"): m.max_new_tokens = MAXNEW
    MUAT[nama] = m; log(f"model {nama} dimuat ({time.time()-t:.0f}s)"); return m

def dekode_greedy(nama, ps, tag, lang=None, nchunk=None):
    """ps = daftar UNIT (potongan); hasil digabung per klip lewat gabung()."""
    m = muat(nama); out = []; t = time.time(); bs = BATCH; i = 0
    while i < len(ps):
        seg = ps[i:i + bs]
        try:
            res = m.transcribe(audio=[str(p) for p in seg], language=lang)
        except torch.cuda.OutOfMemoryError:
            assert bs > 1, "OOM pada batch = 1"
            bs = max(1, bs // 2); torch.cuda.empty_cache(); log(f"OOM {tag} → batch turun ke {bs} (dicatat, bukan fallback senyap)"); continue
        assert len(res) == len(seg), (len(res), len(seg))
        out += [(r.text if hasattr(r, "text") else str(r)).replace("\n", " ").replace("\t", " ").strip() for r in res]
        i += len(seg)
        if (i // max(1, bs)) % 25 == 24: log(f"DENYUT {tag} {100*len(out)//max(1,len(ps))}%")
    out = jaga_unit([out], ps, nchunk, tag)[0]
    log(f"dekode {tag}: selesai ({time.time()-t:.0f}s)"); return [gabung(out, nchunk)]

def dekode_beam(nama, ps, tag, nchunk=None):
    """Jalur HF generate (DOKCEK: main.py jv yang lulus papan + jobs/nbest_es/dekode_nbest.py yang menghasilkan angka di atas).
    Mengembalikan NBEST daftar (peringkat 0..BEAMS-1). Awalan 'language X<asr_text>' dipangkas."""
    w = muat(nama); model, proc = w.model, w.processor; model.eval()
    msgs = [{"role": "system", "content": ""}, {"role": "user", "content": [{"type": "audio", "audio": ""}]}]
    prompt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    hasil = [[] for _ in range(BEAMS)]; t = time.time(); bb = BATCH_BEAM; i = 0
    while i < len(ps):
        seg = ps[i:i + bb]; wavs = []
        for p in seg:
            y, sr = sf.read(str(p), dtype="float32"); assert sr == 16000, p
            wavs.append(y.mean(axis=1) if y.ndim > 1 else y)
        try:
            inputs = proc(text=[prompt] * len(seg), audio=wavs, return_tensors="pt", padding=True).to(model.device).to(model.dtype)
            plen = inputs["input_ids"].shape[1]
            with torch.no_grad():
                g = model.generate(**inputs, max_new_tokens=MAXNEW, num_beams=BEAMS, num_return_sequences=BEAMS, do_sample=False, length_penalty=1.0)
        except torch.cuda.OutOfMemoryError:
            assert bb > 1, "OOM pada batch beam = 1"
            bb = max(1, bb // 2); torch.cuda.empty_cache(); log(f"OOM {tag} → batch beam turun ke {bb} (dicatat, bukan fallback senyap)"); continue
        txt = [x.split("<asr_text>")[-1].replace("\n", " ").replace("\t", " ").strip()
               for x in proc.batch_decode(g.sequences[:, plen:], skip_special_tokens=True, clean_up_tokenization_spaces=False)]
        assert len(txt) == len(seg) * BEAMS, (len(txt), len(seg))
        for j in range(len(seg)):
            for r in range(BEAMS): hasil[r].append(txt[j * BEAMS + r])
        i += len(seg)
        if (i // max(1, bb)) % 25 == 24: log(f"DENYUT {tag} {100*len(hasil[0])//max(1,len(ps))}%")
    hasil = jaga_unit(hasil, ps, nchunk, tag)
    log(f"beam {tag}: selesai x{BEAMS} ({time.time()-t:.0f}s)"); return [gabung(h, nchunk) for h in hasil]

def _pramuat_cuda12():
    """CT2 4.8.2 butuh libcublas.so.12/libcudnn 9, sedangkan torch runtime resmi = CUDA 13 (11 Sep: 3 kegagalan beruntun).
    Di image resmi pustaka CUDA-12 ADA (ikut tensorflow) tetapi tidak di loader path, dan LD_LIBRARY_PATH tak bisa
    diubah dari dalam proses yang sudah jalan → pramuat dgn RTLD_GLOBAL supaya dlopen CT2 menemukannya lewat SONAME.
    `nvidia` = namespace package (__file__ None) → dicari dgn glob site-packages (pelajaran 11 Sep)."""
    import ctypes, glob, site
    akar = set(p for p in sys.path if p.endswith("site-packages"))
    if hasattr(site, "getsitepackages"): akar |= set(site.getsitepackages())
    n = 0; cublas = False
    for a in sorted(akar):
        for f in sorted(glob.glob(os.path.join(a, "nvidia", "*", "lib", "*.so.*"))):
            try: ctypes.CDLL(f, mode=ctypes.RTLD_GLOBAL); n += 1
            except OSError as e: log(f"  pustaka dilewati {os.path.basename(f)}: {str(e)[:60]}")
            if f.endswith("libcublas.so.12"): cublas = True
    log(f"pramuat CUDA-12: {n} pustaka, libcublas.so.12={'ADA' if cublas else 'TIDAK ADA'}")
    return cublas

def dekode_whisper(tag, lang, nchunk=None, units=None):
    """faster-whisper (ct2) — parameter PERSIS spt jobs/whisper_es/dekode_whisper.py yang menghasilkan angka terukur:
    compute_type float16, beam_size 5, condition_on_previous_text=False, vad_filter=False; teks = gabungan segmen.
    Nilai terukur atas kolam v3b: lv3 lang='es' 0,0931→0,0917; +lang=None 0,0913; turbo MERUGIKAN (0,0935).
    Bila pustaka CUDA-12 tidak ada, lintasan ini DILEWATI dgn catatan keras (kehilangan Whisper jauh lebih murah
    daripada merobohkan seluruh submisi); ini bukan fallback senyap."""
    for k in list(MUAT): del MUAT[k]
    torch.cuda.empty_cache()
    if not _pramuat_cuda12():
        log(f"LEWATI {tag}: libcublas.so.12 tidak ada di image → CT2 tak bisa jalan"); return []
    try:
        from faster_whisper import WhisperModel
        t = time.time(); m = WhisperModel(str(ASSETS / "whisper_lv3"), device="cuda", compute_type="float16")
    except Exception as e:
        log(f"LEWATI {tag}: faster-whisper gagal dimuat: {type(e).__name__}: {str(e)[:120]}"); return []
    log(f"whisper dimuat ({time.time()-t:.0f}s)"); out = []
    for i, p in enumerate(units if units is not None else SEG):
        seg, _ = m.transcribe(str(p), language=lang, beam_size=5, condition_on_previous_text=False, vad_filter=False)
        out.append(" ".join(x.text.strip() for x in seg).replace("\n", " ").replace("\t", " ").strip())
        if i % 200 == 199: log(f"DENYUT {tag} {100*(i+1)//max(1,len(SEG))}%")
    del m; log(f"whisper {tag}: selesai ({time.time()-t:.0f}s)"); return [gabung(out, nchunk)]

# ==== v13: Parakeet-TDT FT (keluarga ke-4) — jalur tanpa NeMo (parakeet_rt.py: transformers ParakeetEncoder + TDT greedy salinan NeMo) ====
def dekode_parakeet(tag):
    """Klip ≤ PK_MAKS dtk saja (lainnya ''); klip > 30 dtk dipotong ≤28 dtk dgn pemotong paket (= dekode_rt.py yg diukur). Gagal muat ⇒ LEWATI (catatan keras)."""
    for k in list(MUAT): del MUAT[k]
    torch.cuda.empty_cache()
    try:
        from parakeet_rt import ParakeetRT, potong
        t = time.time(); m = ParakeetRT(str(ASSETS / "parakeet_ft"))
    except Exception as e:
        log(f"LEWATI {tag}: Parakeet gagal dimuat: {type(e).__name__}: {str(e)[:120]}"); return []
    log(f"parakeet dimuat ({time.time()-t:.0f}s)"); out = []
    for i, p in enumerate(WHOLE):
        if DUR[i] > PK_MAKS: out.append(""); continue
        y, sr = sf.read(str(p), dtype="float32"); assert sr == 16000
        y = y.mean(1) if y.ndim > 1 else y
        out.append(m.transkripsi(y) if len(y) / 16000.0 <= 30.0 else " ".join(x for x in (m.transkripsi(c) for c in potong(y, 16000, 28)) if x.strip()))
        if i % 200 == 199: log(f"DENYUT {tag} {100*(i+1)//max(1,len(WHOLE))}%")
    del m; torch.cuda.empty_cache(); log(f"parakeet {tag}: selesai ({time.time()-t:.0f}s)"); return [out]

# ==== v14: Phi-4-multimodal + speech-LoRA FT (keluarga ke-5) — jalur = jobs/phi4ft_es/dekode_zs.py yang diukur (tanpa FA2 di runtime → sdpa) ====
def frasa(t, rmin=4, nmax=8):   # SALINAN PERSIS penjaga frasa harness/ganti_whisperft.py KELUARGA5 (pra-daftar 12)
    w_ = t.split(); i = 0; o = []
    while i < len(w_):
        for n in range(2, nmax + 1):
            g_ = [x.lower() for x in w_[i:i + n]]; r = 1
            while len(g_) == n and [x.lower() for x in w_[i + r * n:i + (r + 1) * n]] == g_: r += 1
            if r >= rmin: o += w_[i:i + n]; i += r * n; break
        else: o.append(w_[i]); i += 1
    return ' '.join(o)
def dekode_phi4(tag):
    """Semua klip; > 30 dtk dipotong ≤28 dtk (pemotong paket), teks potongan digabung spasi → ringkas_loop → frasa. Gagal muat ⇒ LEWATI (catatan keras)."""
    for k in list(MUAT): del MUAT[k]
    torch.cuda.empty_cache()
    try:
        from transformers import AutoModelForCausalLM, AutoProcessor
        from parakeet_rt import potong
        t = time.time(); P4 = ASSETS / "phi4"
        proc = AutoProcessor.from_pretrained(str(P4), trust_remote_code=False)
        m = AutoModelForCausalLM.from_pretrained(str(P4), trust_remote_code=False, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda:0")
        m.load_adapter(str(P4 / "adapter"), adapter_name="speech"); m.set_adapter("speech"); m.eval()
        fa = P4 / "adapter" / "audio_embed.safetensors"   # r2 (29 Sep): encoder audio hasil latih — dimuat persis (= dekode_zs.py gerbang muat)
        if fa.exists():
            from safetensors.torch import load_file
            sa = load_file(str(fa)); PP = dict(m.named_parameters())
            with torch.no_grad():
                for k, v in sa.items(): PP[k].copy_(v.to(PP[k].device, PP[k].dtype))
            assert all(torch.equal(PP[k].detach().to("cpu", v.dtype), v) for k, v in sa.items()), "encoder audio Phi-4 beda sesudah muat"
        assert type(m).__name__ == "Phi4MultimodalForCausalLM", type(m).__name__
    except Exception as e:
        log(f"LEWATI {tag}: Phi-4 gagal dimuat: {type(e).__name__}: {str(e)[:120]}"); return []
    TPL = "<|user|><|audio|>Transcribe the audio clip into text.<|end|><|assistant|>"
    def satu(y):
        x = proc(text=TPL, audio=[y], sampling_rate=16000, return_tensors="pt").to("cuda:0")
        x["audio_input_features"] = x["audio_input_features"].to(torch.bfloat16)
        with torch.no_grad(): g = m.generate(**x, max_new_tokens=440, do_sample=False)
        return (proc.batch_decode(g[:, x["input_ids"].shape[1]:], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0] or "").strip()
    log(f"phi4 dimuat ({time.time()-t:.0f}s)"); out = []
    for i, p in enumerate(WHOLE):
        if sisa() < 5 * 60: out.append(""); continue   # tenggat di dalam lintasan: klip sisa tanpa kandidat Phi-4 (keluarga lain tetap)
        y, sr = sf.read(str(p), dtype="float32"); assert sr == 16000
        y = y.mean(1) if y.ndim > 1 else y
        t_ = satu(y) if len(y) / 16000.0 <= 30.0 else " ".join(x for x in (satu(c) for c in potong(y, 16000, 28)) if x)
        out.append(frasa(ringkas_loop(t_)))
        if i % 200 == 199: log(f"DENYUT {tag} {100*(i+1)//max(1,len(WHOLE))}%")
    del m; torch.cuda.empty_cache(); log(f"phi4 {tag}: selesai ({time.time()-t:.0f}s)"); return [out]

# ==== v6: VibeVoice-ASR 9B ZS (keluarga ketiga) ====
# Jalur = jobs/zsbaru_es/dekode_vv.py yang mengukur 15,48 di dev (context_info campur es-en; batch 1: batch>1 menggeser keluaran lewat padding).
# Kode = subset vendored microsoft/VibeVoice @1541f590 (vv_kode/, MIT; dpm_solver TTS distub krn diffusers tak ada di runtime).
# Attention: runtime lomba TANPA flash-attn → sdpa (terukur batch 1: FA2 vs sdpa beda kata 2,75%). TENGGAT DI DALAM lintasan: berhenti rapi,
# klip sisa tanpa kandidat VibeVoice (ROVER memakai keluarga lain) — satu lintasan panjang tak boleh menjebol batas 2 jam.
VV_CTX = "Casual voice-note conversation between bilingual speakers who switch freely between Spanish and English within and across sentences."
def dekode_vibevoice(tag, units=None):
    import re as _re
    for k in list(MUAT): del MUAT[k]
    torch.cuda.empty_cache()
    sys.path.insert(0, str(SRC / "vv_kode"))
    from vibevoice.modular.modeling_vibevoice_asr import VibeVoiceASRForConditionalGeneration
    from vibevoice.processor.vibevoice_asr_processor import VibeVoiceASRProcessor
    t = time.time()
    proc = VibeVoiceASRProcessor.from_pretrained(str(ASSETS / "vibevoice_asr"), language_model_pretrained_name=str(ASSETS / "qwen25_tok"))
    model = VibeVoiceASRForConditionalGeneration.from_pretrained(str(ASSETS / "vibevoice_asr"), dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    log(f"vibevoice dimuat ({time.time()-t:.0f}s)"); out = []; batas = BUDGET - CADANGAN - 60; berhenti = False
    for i, p in enumerate(units if units is not None else WHOLE):
        if not berhenti and time.time() - T0 > batas:
            berhenti = True; log("DEGRADASI: tenggat lintasan VibeVoice → klip sisa tanpa kandidat VibeVoice")
        if berhenti: out.append(""); continue
        inp = proc(audio=[str(p)], sampling_rate=None, return_tensors="pt", padding=True, add_generation_prompt=True, context_info=VV_CTX)
        inp = {k: v.to("cuda") if isinstance(v, torch.Tensor) else v for k, v in inp.items()}
        with torch.no_grad():
            g = model.generate(**inp, max_new_tokens=4096, do_sample=False, pad_token_id=proc.pad_id, eos_token_id=proc.tokenizer.eos_token_id)
        g = g[0, inp["input_ids"].shape[1]:]
        e = (g == proc.tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
        if len(e): g = g[:e[0] + 1]
        raw = proc.decode(g, skip_special_tokens=True); seg = proc.post_process_transcription(raw)
        txt = " ".join(str(x.get("text", "")).strip() for x in seg) if seg else _re.sub(r'[\[\]{}"]', " ", raw)
        out.append(" ".join(txt.split()))
        if i % 100 == 99: log(f"DENYUT {tag} {100*(i+1)//max(1,len(names))}%")
    del model; torch.cuda.empty_cache(); log(f"vibevoice {tag}: selesai ({time.time()-t:.0f}s)")
    if os.environ.get("LIT_LOG_VERBOSE") == "1":   # HANYA uji devset lokal kita (platform tak memasang env ini): simpan utk menilai VibeVoice sendiri
        with open(OUT.parent / "vv_dev.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["audio_filename", "transcript"]); [w.writerow([n, x]) for n, x in zip(names, out)]
    return [out]

# ==== v9: Qwen3-Omni-30B-A3B + LoRA lengan B (FP8) — keluarga ke-4 ====
# Terukur (dev155, skala sama dgn gerbang v8c): inti tunggal 9,11 (r3 10,51) · kolam Δk8 −0,48 (A −0,66 · B −0,20) · bootstrap k1 Δ −0,76
#   CI95 [−1,23, −0,31] (cpu_es 1820bt). Unit = CAMPUR (klip utuh ≤ LIT_FTSEG dtk, potongan 12 dtk di atasnya) — skala dev = klip utuh.
#   vLLM di SUBPROSES (induk sudah menyentuh CUDA). Tenggat: subproses dihentikan rapi; unit tanpa hasil = '' (ROVER memakai keluarga lain).
#   Penjaga loop (run ≥6 kata identik → 1) diterapkan PER KLIP seperti harness.
# v11 (25 Sep): UNIT OMNI SENDIRI utk klip > LIT_FTSEG — potongan ≤ LIT_OMNI_SEG dtk (28) alih-alih 12 dtk milik Qwen. Terukur di 3 lengan AUDIO panjang
#   (omnipanjang_es 0845op + cpu_es 0920op; Omni FP8 v10, kolam v10k): Omni sendiri 12 dtk = TERBURUK di semua lengan & lipatan; kolam L28 vs L12
#   k8 −0,19 (A −0,26 · B −0,08) · k18 −0,17 (A −0,17 · B −0,18) · k4 −0,01. Gerbang pra-daftar (L* dipilih di k8 = 40, konfirmasi k18 ≤ −0,15)
#   MELESET tipis (−0,12); dipilih 28 atas bobot bukti (kedua arah validasi silang konsisten, tak ada lipatan memburuk). LIT_OMNI_SEG=0 → perilaku v10k persis.
OMNI_SEG = float(os.environ.get("LIT_OMNI_SEG", "28"))
OMNI_U, NCHUNK_OMNI = list(CAMPUR), list(NCHUNK_CAMPUR)
if ADA_OMNI and SEGMEN > 0 and FT_SEG_AMBANG > 0 and OMNI_SEG > 0:
    OMNI_U, NCHUNK_OMNI = [], []; _od = SRC / "seg_omni"; _od.mkdir(exist_ok=True)
    for i in range(len(names)):
        if DUR[i] > FT_SEG_AMBANG:
            y, sr = sf.read(str(paths[i]), dtype="float32")
            if y.ndim > 1: y = y.mean(axis=1)
            try:
                from qwen_asr.inference.utils import split_audio_into_chunks as _sac
                _b = [c for c, _ in _sac(y, sr, max_chunk_sec=OMNI_SEG)]
            except Exception as e:   # cadangan dicatat, bukan senyap: unit Omni = potongan paket (perilaku v10k utk klip ini)
                log(f"  unit Omni {OMNI_SEG:.0f} dtk gagal ({type(e).__name__}) → potongan paket"); _b = None
            if _b is None:
                OMNI_U += SEG[_OFF[i]:_OFF[i + 1]]; NCHUNK_OMNI.append(NCHUNK[i]); continue
            for j, b in enumerate(_b):
                q = _od / f"{i:04d}_{j:02d}.wav"
                if not q.exists() or sf.info(str(q)).frames != len(b): sf.write(str(q), b.astype(np.float32), 16000)
                OMNI_U.append(str(q))
            NCHUNK_OMNI.append(len(_b))
        else:
            OMNI_U.append(WHOLE[i]); NCHUNK_OMNI.append(1)
    log(f"unit Omni: potongan <={OMNI_SEG:.0f} dtk utk klip >{FT_SEG_AMBANG:.0f} dtk")
def dekode_omni(tag):
    for k in list(MUAT): del MUAT[k]
    torch.cuda.empty_cache()
    keluar = SRC / "omni_out.json"; spec = SRC / "omni_spec.json"
    json_ = __import__("json")
    json_.dump({"model": str(ASSETS / "omni_fp8"), "keluar": str(keluar), "units": OMNI_U,
                "maxseq": int(os.environ.get("LIT_OMNI_MAXSEQ", "8")), "gpu_util": float(os.environ.get("LIT_OMNI_GPU", "0.85")),
                "maxlen": int(os.environ.get("LIT_OMNI_MAXLEN", "8192")), "maxnew": 448, "chunk": 64}, open(spec, "w", encoding="utf-8"))
    t = time.time(); batas = max(120.0, sisa() - 25 * 60)   # sisakan ±25 mnt utk VibeVoice/Whisper/ROVER sesudahnya
    # SESI PROSES BARU + bunuh SELURUH grup setelahnya (24 Sep, 1945pk: EngineCore vLLM bisa menggantung/yatim memegang GPU; timeout
    #   subprocess.run hanya membunuh anak langsung). Hasil ditulis atomik per chunk oleh anak, jadi membunuh grup tak pernah membuang hasil.
    import signal as _sig
    pr = subprocess.Popen([sys.executable, str(SRC / "tahap_omni.py"), str(spec)], start_new_session=True)
    try:
        rc = pr.wait(timeout=batas)
        if rc != 0: log(f"DEGRADASI: subproses Omni gagal (rc={rc}) → hasil parsial dipakai")
    except subprocess.TimeoutExpired:
        log(f"DEGRADASI: tenggat lintasan Omni ({batas:.0f}s) → unit sisa tanpa kandidat Omni")
    finally:
        try: os.killpg(pr.pid, _sig.SIGKILL)
        except ProcessLookupError: pass
        try: pr.wait(timeout=30)
        except subprocess.TimeoutExpired: pass
        time.sleep(3)
    torch.cuda.empty_cache()
    hasil = json_.load(open(keluar, encoding="utf-8")) if keluar.exists() else []
    if len(hasil) != len(OMNI_U): log("Omni: tanpa keluaran utuh → keluarga Omni dilewati"); return []
    out = [ringkas_loop(x) for x in gabung(hasil, NCHUNK_OMNI)]
    log(f"omni {tag}: selesai ({time.time()-t:.0f}s)")
    if os.environ.get("LIT_LOG_VERBOSE") == "1":   # HANYA uji devset lokal kita (platform tak memasang env ini): simpan utk menilai Omni sendiri
        with open(OUT.parent / "omni_dev.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["audio_filename", "transcript"]); [w.writerow([n, x]) for n, x in zip(names, out)]
    return [out]

# --- RENCANA: urutan prioritas menurut nilai terukur per lintasan (lihat docstring) ---
KAND = []            # daftar daftar-teks (tiap unsur = satu sistem, panjang = len(names))
SLOT = {}            # nama sistem -> daftar teks (utk rakit_1 ens_v1)
def jalankan(nama_sistem, fn, *a, **kw):
    hasil = fn(*a, **kw)
    if not hasil: log(f"  {nama_sistem} tidak menghasilkan kandidat (dilewati)"); return
    for h in hasil: assert len(h) == len(names), (nama_sistem, len(h))
    KAND.extend(hasil)
    for i, h in enumerate(hasil): SLOT[nama_sistem if len(hasil) == 1 else f"{nama_sistem}{i}"] = h
    log(f"+ {nama_sistem}: kolam kandidat = {len(KAND)} sistem | sisa anggaran {sisa()/60:.1f} mnt")

_t1 = time.time()
jalankan("r2ft", dekode_greedy, "ckpt_r2ft", CAMPUR, "r2ft", nchunk=NCHUNK_CAMPUR)   # r2ft UTUH (terukur rugi bila dipotong di dev); v8: klip > 60 dtk dipotong
T_PASS1 = time.time() - _t1
log(f"lintasan greedy pertama: {T_PASS1/60:.1f} mnt (termasuk muat model) — dasar taksiran anggaran")
if IS_SMOKE:
    log("SMOKE MODE (eksplisit): r2ft greedy saja, tanpa beam/ensemble — hanya menguji pipa")
    final = [pasca(t) for t in SLOT["r2ft"]]
else:
    # Urutan = NILAI TERUKUR per lintasan (ablasi 12 Sep, harness/ablasi_kolam.py + kurva_rencana.py).
    # Kurva degradasi (fold bersih): r2ft 0,1105 → +beam 0,1007 → +tempo 0,0975 → +r1 0,0963 → +ens 0,0949
    #   → +r2_beam 0,0935 → +r2 0,0935 → +zs_es → +r2_tempo 0,0923. Terpotong di mana pun tetap > v2 (0,1019).
    # Anggaran 115 mnt + tempo 1,10 dibuang: SEMUA kecuali tempo r2 muat (106 mnt terukur) → sasaran ≈0,0915.
    # v6 (21 Sep, harness/ablasi_v6.py di lengan panjang k=8): VibeVoice (±43 mnt platform) masuk; DIBUANG r2ft_tempo, r1, r2, zs_es, r2_tempo
    #   (rugi +0,08 di lengan panjang; v6 9,05 vs v5 9,37). Proyeksi ±102 mnt platform (v5 nyata 101,6). Urutan: VibeVoice DINI supaya tak terpangkas,
    #   lalu menurut nilai: whisper_auto > r2_beam > zs_none (yang terakhir dipangkas perencana bila terlambat).
    RENCANA = [("r2ft_beam", lambda: dekode_beam("ckpt_r2ft", CAMPUR, "r2ft_beam", nchunk=NCHUNK_CAMPUR), (0, 1, 0, 0))]
    # v9: Omni DINI (bobot 0,25 = keluarga terkuat setelah Qwen) — sebelum VibeVoice yang punya tenggat internal
    if ADA_OMNI: RENCANA.append(("omni", lambda: dekode_omni("omni"), (0, 0, 0, 0)))
    if ADA_PARAKEET: RENCANA.append(("parakeet", lambda: dekode_parakeet("parakeet"), (0, 0, 0, 0)))   # v13: murah (RTF ±0,003), sebelum Whisper
    if ADA_PHI4: RENCANA.append(("phi4", lambda: dekode_phi4("phi4"), (0, 0, 0, 0)))   # v14: ±12 mnt taksiran A100 (dev 155 klip 136 dtk di RTX PRO)
    if ADA_WHISPER: RENCANA.append(("whisper_es", lambda: dekode_whisper("whisper_es", "es", nchunk=NCHUNK_UTUH, units=WHOLE), (0, 0, 1, 0)))
    if ADA_VV: RENCANA.append(("vibevoice", lambda: dekode_vibevoice("vibevoice", units=WHOLE), (0, 0, 0, 1)))
    if ADA_WHISPER: RENCANA.append(("whisper_auto", lambda: dekode_whisper("whisper_auto", None, nchunk=NCHUNK_UTUH, units=WHOLE), (0, 0, 1, 0)))
    RENCANA += [("r2_beam", lambda: dekode_beam("ckpt_r2", SEG, "r2_beam"), (0, 1, 0, 0))]
    if ADA_BASE: RENCANA.append(("zs_none", lambda: dekode_greedy("base", SEG, "zs_none"), (1, 0, 0, 0)))
    sec_g = T_PASS1; sec_b = 2.5 * sec_g; sec_w = 1.5 * sec_g; sec_v = 14 * sec_g   # v6: VibeVoice ±14× greedy (dev: 620 vs 44 dtk)   # tarif per LINTASAN (kini per unit; walau unit bertambah, total audio tetap)   # tarif beam & Whisper ditaksir dari greedy sampai terukur sendiri
    for nama_sistem, fn, (ng, nb, nw, nv) in RENCANA:
        perkiraan = ng * sec_g + nb * sec_b + nw * sec_w + nv * sec_v + 60   # +60 dtk muat model
        if nama_sistem == "omni": perkiraan = 18 * 60   # v9: taksiran muat vLLM FP8 + dekode (diukur ulang di uji image resmi)
        if nama_sistem == "parakeet": perkiraan = 4 * 60   # v13: muat ±10 dtk + dekode RTF ±0,003 (592 klip ±1–2 mnt)
        if nama_sistem == "phi4": perkiraan = 15 * 60   # v14
        if perkiraan > sisa():
            log(f"LEWATI {nama_sistem}: perkiraan {perkiraan/60:.1f} mnt > sisa {sisa()/60:.1f} mnt"); continue
        t0 = time.time(); jalankan(nama_sistem, fn); dt = time.time() - t0
        if nama_sistem in ("omni", "parakeet", "phi4"): pass   # v9/v13/v14: bukan lintasan tarif-greedy (ng=0) — jangan bagi nol
        elif nb: sec_b = dt / nb
        elif nw: sec_w = dt / nw
        elif nv: sec_v = dt
        else: sec_g = 0.5 * sec_g + 0.5 * dt / ng
        log(f"  tarif: greedy {sec_g/60:.1f} | beam {sec_b/60:.1f} | whisper {sec_w/60:.1f} mnt/lintasan")
    # rakitan v1/v2 = kandidat berbiaya NOL (ablasi: +0,0016 bila ada)
    if "r1" in SLOT and "zs_none" in SLOT:
        for tag, dasar, pre in (("ens_v2", "r2ft", "r2ft_t"), ("ens_v1", "r2", "r2_t")):
            if dasar not in SLOT: continue
            tv = [SLOT[k] for k in SLOT if k.startswith(pre)]
            KAND.append([rakit_1(SLOT[dasar][i], SLOT["r1"][i], [SLOT["zs_none"][i]], [x[i] for x in tv]) for i in range(len(names))])
            log(f"+ {tag} (biaya nol): kolam = {len(KAND)} sistem")
    n_buang = n_klip = n_tipis = 0
    final = []
    for i in range(len(names)):
        kand = [pasca(k[i]) for k in KAND if k[i]]
        bersih = [t for t in kand if lolos_jaga(t, i)]
        if len(bersih) < len(kand): n_buang += len(kand) - len(bersih); n_klip += 1
        if len(bersih) < 3: n_tipis += 1
        final.append(mbr_pilih_1(bersih or kand))
    log(f"rakit MBR atas {len(KAND)} kandidat/klip")
    log("penjaga durasi diterapkan")   # hitungan dibuang/tipis = turunan data tes -> TIDAK dicetak (aturan resmi: jangan log info data tes)
    # ==== v5: ROVER keluarga (urutan anggota = evaluator_lipat.kolam: menentukan pemecah seri, jadi DIJAGA sama) ====
    P_W = float(os.environ.get("LIT_P_W", "0.25"))
    URUT_Q = (["r2ft"] + [f"r2ft_beam{r}" for r in range(BEAMS)] + [f"r2ft_tempo{k}" for k in range(len(TEMPO))] + ["r2"]
              + [f"r2_beam{r}" for r in range(BEAMS)] + [f"r2_tempo{k}" for k in range(len(TEMPO_R2))] + ["r1", "zs_none", "zs_es"])
    URUT_W = ["whisper_es", "whisper_auto"]
    anggota_q = [SLOT[k] for k in URUT_Q if k in SLOT]; anggota_w = [SLOT[k] for k in URUT_W if k in SLOT]
    anggota_v = [SLOT["vibevoice"]] if "vibevoice" in SLOT else []
    anggota_o = [SLOT["omni"]] if "omni" in SLOT else []
    PQ, PW, PN = (0.65, 0.25, 0.10) if anggota_v else ((1 - P_W, P_W, 0.0) if anggota_w else (1.0, 0.0, 0.0))   # v6: bobot terukur lengan panjang
    log(f"ROVER keluarga: {len(anggota_q)} Qwen, {len(anggota_w)} Whisper, {len(anggota_v)} VibeVoice · bobot {PQ:.2f}/{PW:.2f}/{PN:.2f}")
    if os.environ.get("LIT_ROVER", "1") == "1" and anggota_q:
        for k in list(MUAT): del MUAT[k]
        torch.cuda.empty_cache()
        if anggota_o:   # v9: bobot PRA-DAFTAR yang lolos gerbang (1820bt); tanpa VibeVoice → susunan tanpa-VV (harness/pilih_paket_omni.py)
            PQ, PW, PN, PO = (0.45, 0.22, 0.08, 0.25) if anggota_v else (0.50, 0.25, 0.0, 0.25)
            log(f"ROVER v9: + Omni · bobot {PQ:.2f}/{PW:.2f}/{PN:.2f}/{PO:.2f}")
            tugas = [([([a[i] for a in anggota_q], PQ), ([a[i] for a in anggota_w], PW), ([a[i] for a in anggota_v], PN), ([a[i] for a in anggota_o], PO)], DUR[i]) for i in range(len(names))]
            if "parakeet" in SLOT:   # v13: keluarga ke-4 Parakeet 0,12 (lainnya ×0,88) HANYA klip ≤ PK_MAKS dgn teks — klip lain memakai susunan v12 PERSIS
                pk = SLOT["parakeet"]; n_pk = 0
                for i in range(len(names)):
                    if DUR[i] <= PK_MAKS and pk[i].strip():
                        tugas[i] = ([(tk, bk * 0.88) for tk, bk in tugas[i][0]] + [([pk[i]], 0.12)], DUR[i]); n_pk += 1
                log(f"ROVER v13: + Parakeet 0,12 (lainnya ×0,88) di klip ≤ {PK_MAKS:g} dtk")
            if "phi4" in SLOT:   # v14: keluarga ke-5 Phi-4 W5 di SEMUA klip dgn teks (semua keluarga v13, termasuk Parakeet, ×(1−W5)) = evaluator KELUARGA5
                x5 = SLOT["phi4"]
                for i in range(len(names)):
                    if x5[i].strip():
                        tugas[i] = ([(tk, bk * (1 - W5)) for tk, bk in tugas[i][0]] + [([x5[i]], W5)], DUR[i])
                log(f"ROVER v14: + Phi-4 {W5:.2f} (lainnya ×{1 - W5:.2f})")
            fn_rover = rover_kel_n_args
        else:
            tugas = [([a[i] for a in anggota_q], [a[i] for a in anggota_w], [a[i] for a in anggota_v], DUR[i], PQ, PW, PN) for i in range(len(names))]
            fn_rover = rover_kel3_args
        import multiprocessing as mp
        t = time.time(); tenggat = max(60.0, BUDGET - 90 - (time.time() - T0))
        pool = mp.get_context("fork").Pool(max(1, min(22, (os.cpu_count() or 2) - 2)))   # anak murni Python, tak menyentuh CUDA
        try:
            hasil = pool.map_async(fn_rover, tugas, chunksize=1).get(timeout=tenggat)
            final = [h if h else f for h, f in zip(hasil, final)]; log(f"ROVER selesai ({time.time()-t:.0f}s)")
        except mp.TimeoutError:
            log(f"DEGRADASI: ROVER melewati tenggat ({tenggat:.0f}s) -> keluaran MBR v4b dipakai")
        finally:
            pool.terminate(); pool.join()
    else:
        log("ROVER dimatikan / tanpa anggota Qwen -> keluaran MBR v4b")
    if os.environ.get("LIT_LOG_VERBOSE") == "1":   # 24 Sep UJI PENENTU v9 — HANYA uji devset lokal kita (platform tak memasang env ini):
        #   dump SEMUA kandidat per sistem + urutan anggota + bobot + keluaran, utk WER per anggota & rakit ulang offline (harus identik).
        import json as _json
        _json.dump({"names": names, "dur": DUR, "slot": SLOT, "urut_q": [k for k in URUT_Q if k in SLOT], "urut_w": [k for k in URUT_W if k in SLOT],
                    "bobot": [PQ, PW, PN, (0.25 if "omni" in SLOT else 0.0)], "pk_maks": PK_MAKS, "w5": W5, "final": final}, open(OUT.parent / "kand_v9.json", "w", encoding="utf-8"), ensure_ascii=False)
assert len(final) == len(names), "jumlah hipotesis != jumlah klip"
def _write(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["audio_filename", "transcript"]); [w.writerow([n, t]) for n, t in zip(names, final)]
    return path
try: out = _write(OUT)
except PermissionError: out = _write(SRC / "submission.csv"); log("submission/ tidak bisa ditulis → src/submission.csv (entrypoint menyalin)")
log(f"submission ditulis → {out} | total {(time.time()-T0)/60:.1f} mnt")
