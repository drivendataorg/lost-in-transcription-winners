"""Lost in Transcription — track Spanyol-Inggris. Submisi v3 (12 Sep 2026): BEAM-8 + MBR.
Perubahan vs v2 (papan 0,1389): dekode beam-8 n-best (jalur HF generate; .transcribe() tidak punya beam) dan
perakitan MBR/konsensus menggantikan wasit-blok+TTA. Terukur di fold bersih per-penutur 155 klip (skorer resmi):
  greedy r2 0,1133 -> beam-8 r2 0,1015 (p 0,994, r2 TIDAK pernah melihat devset = bebas kontaminasi)
  r2ft fold beam peringkat-1 0,0985 (satu sistem mengalahkan seluruh ensemble greedy v2 = 0,1019)
  MBR 19 kandidat 0,0935 -> +n-best 0,0899 (validasi silang jujur 0,0915); plafon oracle 0,0607
JEBAKAN yang ditambal: keluaran jalur HF diawali 'language English<asr_text>' (model SFT melafalkannya) -> WAJIB dipangkas.
ANGGARAN: v2 nyata = 60 mnt utk 592 klip (7 lintasan greedy). Lintasan dijalankan menurut prioritas terukur; sesudah tiap
lintasan waktu diproyeksikan ulang dari kecepatan NYATA dan sisa rencana dipangkas. Kandidat seadanya tetap dirakit MBR.
SMOKE (batas 60 dtk): r2ft greedy saja, dicatat eksplisit. Tanpa fallback senyap: aset hilang -> berhenti dgn error.
Runtime: Python 3.12, torch 2.11+cu130, transformers 4.57.6, qwen-asr 0.0.6, 1xA100 80GB, <=2 jam, tanpa jaringan."""
import csv, os, subprocess, sys, time
from pathlib import Path
import numpy as np, torch, librosa, soundfile as sf
sys.path.insert(0, str(Path(__file__).resolve().parent)); from lit_es import rakit_1, pasca, mbr_pilih_1

ROOT = Path("/code_execution"); DATA = ROOT / "data"; SRC = Path(__file__).resolve().parent; OUT = ROOT / "submission" / "submission.csv"
ASSETS = SRC / "assets"; IS_SMOKE = os.environ.get("LOST_IN_TRANSCRIPTION_IS_SMOKE", "0") == "1"; T0 = time.time()
BUDGET = float(os.environ.get("LIT_BUDGET_MIN", "115")) * 60; CADANGAN = 8 * 60   # 12 Sep: diukur di A100 + log submisi v2 (klip UJI 1,70x lebih mahal/klip drpd klip dev)
# tempo 1,10 DIBUANG utk r2ft: diukur 12 Sep, 3 tempo (0,90/0,95/1,05) = 4 tempo (0,0903 identik) -> hemat 1 lintasan (9,8 mnt di 592 klip)
TEMPO = ["0.90", "0.95", "1.05"]; TEMPO_R2 = ["0.90", "0.95", "1.05", "1.10"]; BATCH = 16; BATCH_BEAM = 8; MAXNEW = 1024; BEAMS = 8
def log(*a): print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)
def sisa(): return BUDGET - CADANGAN - (time.time() - T0)
for d in ("ckpt_r2ft", "ckpt_r2", "ckpt_r1", "base"): assert (ASSETS / d / "config.json").exists(), f"aset hilang: {ASSETS / d}"
ADA_WHISPER = (ASSETS / "whisper_lv3" / "model.bin").exists()   # v4: aset OPSIONAL; bila tak ada, lintasan Whisper tidak dijadwalkan
fmt = DATA / "submission_format.csv"; meta = DATA / "test_metadata.csv"
names = [r["audio_filename"] for r in csv.DictReader(open(fmt if fmt.exists() else meta, encoding="utf-8"))]
log(f"clips: {len(names)} | smoke={IS_SMOKE} | cuda={torch.cuda.is_available()} | budget={BUDGET/60:.0f} mnt")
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
# (+10,3 poin); potong di batas ujaran lalu gabung 0,2302 (potensi 10,9 poin). Dev kita 12,9 dtk, klip UJI ~20-22 dtk -> rezim durasi kita salah.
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
    log(f"segmentasi: {len(names)} klip -> {len(SEG)} unit (potong <={SEGMEN:.0f} dtk; median {np.median(NCHUNK):.0f} unit/klip)")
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
        if (i // max(1, bs)) % 25 == 24: log(f"DENYUT {tag} {len(out)}/{len(ps)}")
    log(f"dekode {tag}: {len(out)} unit ({time.time()-t:.0f}s)"); return [gabung(out, nchunk)]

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
        if (i // max(1, bb)) % 25 == 24: log(f"DENYUT {tag} {len(hasil[0])}/{len(ps)}")
    log(f"beam {tag}: {len(hasil[0])} unit x{BEAMS} ({time.time()-t:.0f}s)"); return [gabung(h, nchunk) for h in hasil]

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
        if i % 200 == 199: log(f"DENYUT {tag} {i+1}/{len(SEG)} unit")
    del m; log(f"whisper {tag}: {len(out)} unit ({time.time()-t:.0f}s)"); return [gabung(out, nchunk)]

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
jalankan("r2ft", dekode_greedy, "ckpt_r2ft", WHOLE, "r2ft", nchunk=NCHUNK_UTUH)   # r2ft UTUH: terukur rugi bila dipotong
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
    RENCANA = [("r2ft_beam", lambda: dekode_beam("ckpt_r2ft", WHOLE, "r2ft_beam", nchunk=NCHUNK_UTUH), (0, 1, 0)),
               ("r2ft_tempo", lambda: [dekode_greedy("ckpt_r2ft", [str(tempo_dir(t) / p.name) for p in paths], f"r2ft_t{t}", nchunk=NCHUNK_UTUH)[0] for t in TEMPO], (len(TEMPO), 0, 0)),
               ("r1", lambda: dekode_greedy("ckpt_r1", SEG, "r1"), (1, 0, 0)),
               ("zs_none", lambda: dekode_greedy("base", SEG, "zs_none"), (1, 0, 0)),
               ("r2_beam", lambda: dekode_beam("ckpt_r2", SEG, "r2_beam"), (0, 1, 0)),
               ("r2", lambda: dekode_greedy("ckpt_r2", SEG, "r2"), (1, 0, 0))]
    # v4: Whisper large-v3 (aset opsional). Terukur atas kolam v3b: lang='es' −0,0014 (0,0931→0,0917); +lang=None −0,0004 lagi (0,0913).
    # turbo DITOLAK terukur (0,0935 = lebih buruk dari tanpa Whisper). Ditaruh sesudah lintasan Qwen bernilai lebih tinggi per menit.
    if ADA_WHISPER: RENCANA.append(("whisper_es", lambda: dekode_whisper("whisper_es", "es", nchunk=NCHUNK_UTUH, units=WHOLE), (0, 0, 1)))
    # eval_es.sh: nilai bahasa yang DIUKUR = "Spanish" (ZS Spanish 16,82 vs none 23,71), bukan "es"
    RENCANA.append(("zs_es", lambda: dekode_greedy("base", SEG, "zs_es", lang="Spanish"), (1, 0, 0)))
    if ADA_WHISPER: RENCANA.append(("whisper_auto", lambda: dekode_whisper("whisper_auto", None, nchunk=NCHUNK_UTUH, units=WHOLE), (0, 0, 1)))
    # tempo r2 TERAKHIR: 4 lintasan utk +0,0016 = nilai per menit terendah
    RENCANA.append(("r2_tempo", lambda: [dekode_greedy("ckpt_r2", tempo_unit(t), f"r2_t{t}")[0] for t in TEMPO_R2], (len(TEMPO_R2), 0, 0)))
    sec_g = T_PASS1; sec_b = 2.5 * sec_g; sec_w = 1.5 * sec_g   # tarif per LINTASAN (kini per unit; walau unit bertambah, total audio tetap)   # tarif beam & Whisper ditaksir dari greedy sampai terukur sendiri
    for nama_sistem, fn, (ng, nb, nw) in RENCANA:
        perkiraan = ng * sec_g + nb * sec_b + nw * sec_w + 60   # +60 dtk muat model
        if perkiraan > sisa():
            log(f"LEWATI {nama_sistem}: perkiraan {perkiraan/60:.1f} mnt > sisa {sisa()/60:.1f} mnt"); continue
        t0 = time.time(); jalankan(nama_sistem, fn); dt = time.time() - t0
        if nb: sec_b = dt / nb
        elif nw: sec_w = dt / nw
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
    log(f"penjaga durasi: {n_buang} kandidat dibuang ({n_klip} klip terpengaruh) | klip dgn sisa kandidat <3: {n_tipis}/{len(names)}")
assert len(final) == len(names), "jumlah hipotesis != jumlah klip"
def _write(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["audio_filename", "transcript"]); [w.writerow([n, t]) for n, t in zip(names, final)]
    return path
try: out = _write(OUT)
except PermissionError: out = _write(SRC / "submission.csv"); log("submission/ tidak bisa ditulis → src/submission.csv (entrypoint menyalin)")
log(f"wrote {len(final)} rows → {out} | total {(time.time()-T0)/60:.1f} mnt")
