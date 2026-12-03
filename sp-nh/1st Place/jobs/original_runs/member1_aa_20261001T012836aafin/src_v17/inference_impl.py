"""v13 (= v12 + anggota CTC-7B+KenLM sbg PEMILIH ROVER bila models/ctc/ctc.json ada; tanpa itu = v12 persis). v12 (= v11 + pivot ROVER tetap via dekode.json rover_pivot): inferensi ENSEMBLE BENIH (multi-LoRA + multi-decoder) + ROVER per klip, dipanggil main.py (pembungkus log aman).

Aturan: tiap klip diproses independen (undian sampling per klip dari identitas berkas; ROVER hanya menggabungkan
keluaran beberapa model pada klip yang sama). Log: hanya progres i/N via wrapper.
Struktur models/: lora_0..lora_k (lora.safetensors+lora.json), dec_0..dec_k (decoder.safetensors), lid/, dekode.json.
"""
import csv, os, sys, time, json, math, collections
from pathlib import Path
import numpy as np, torch, librosa
ROOT = Path(os.environ.get('LIT_ROOT', '/code_execution')); DATA = ROOT / 'data'; SRC = Path(__file__).resolve().parent; OUT = ROOT / 'submission' / 'submission.csv'; T0 = time.time()
sys.path.insert(0, str(SRC)); from konvensi import terapkan; from omni_hf import muat, muat_int8; from rute import fitur_encoder, muat_routing, LIDDialek, encoder_lora, fitur_encoder_dgn
import dekode, sentencepiece as spm, pasca
from rover import rover
from norm_skor import normalize_text; from konvensi_slr import selaraskan; from potong_ulang import potong_ulang
LEKS = json.load(open(SRC / 'leksikon_kapital.json', encoding='utf-8'))
def log(*a): print(f'[{time.time()-T0:7.1f}s]', *a, flush=True)
# 21 Sep: daftar klip WAJIB dari test_metadata.csv (manifest resmi panitia); submission_format.csv hanya cadangan.
MAN = DATA / 'test_metadata.csv' if (DATA / 'test_metadata.csv').exists() else DATA / 'submission_format.csv'
names = [r['audio_filename'] for r in csv.DictReader(open(MAN))]
dev = 'cuda' if torch.cuda.is_available() else 'cpu'; DT = torch.bfloat16 if dev == 'cuda' else torch.float32; log(f'device {dev} | torch {torch.__version__}')
MD = SRC / 'models' / 'omni7b'; INT8 = (MD / 'INT8').exists(); m = (muat_int8 if INT8 else muat)(str(MD), device=dev, dtype=DT); cfg = m.cfg
sp = spm.SentencePieceProcessor(model_file=str(MD / 'omniASR_tokenizer_written_v2.model')); assert sp.get_piece_size() == cfg['vocab']
LID = {k.split('_')[0]: v for k, v in cfg['lang_ids'].items()}; log('model dimuat | lang_ids', LID)
RUTE, SETS = muat_routing(m, str(SRC / 'models'), dev, DT, log); LIDD = LIDDialek(str(SRC / 'models' / 'lid')); log('LID dialek dimuat: kelas', LIDD.kelas)
MODELS = SRC / 'models'
LORAS = sorted([p for p in MODELS.glob('lora_*') if (p / 'lora.safetensors').exists()], key=lambda p: p.name)
DECS = sorted([p for p in MODELS.glob('dec_*') if (p / 'decoder.safetensors').exists()], key=lambda p: p.name)
assert LORAS and len(LORAS) == len(DECS), (len(LORAS), len(DECS))
if not LORAS: raise SystemExit('GAGAL: models/lora_* tidak ada')
DK = json.load(open(MODELS / 'dekode.json')) if (MODELS / 'dekode.json').exists() else {}
BEAM = int(DK.get('beam', 1)); ALPHA = float(DK.get('alpha', 0.6)); LID_THR = float(DK.get('lid_thr', 1.01)); BATCH = int(DK.get('batch', 8)); FRAME_BUDGET = int(DK.get('frame_budget', 12000))
ROVER_PIVOT = int(DK.get('rover_pivot', -1)); SAMP_N = int(DK.get('samp_n', 0)); SAMP_T = float(DK.get('samp_temp', 0.7)); SAMP_EPS = float(DK.get('samp_eps', 0.01)); SAMP_SEED = int(DK.get('samp_seed', 14))
if len(LORAS) >= 3 and SAMP_N > 4:
    log(f'ensemble {len(LORAS)} benih: samp_n diturunkan {SAMP_N} -> 4 supaya muat batas 2 jam (keluaran tetap dipilih per klip)'); SAMP_N = 4
log(f'ENSEMBLE {len(LORAS)} benih | samp_n {SAMP_N} temp {SAMP_T} eps {SAMP_EPS} lid_thr {LID_THR} batch {BATCH}')
MAKS = 38.0; SR = 16000
def potong(y):
    if len(y) / SR <= MAKS: return [y]
    n = math.ceil(len(y) / SR / MAKS); batas = [0]; win = int(0.4 * SR)
    for k in range(1, n):
        pusat = int(len(y) * k / n); lo = max(batas[-1] + SR, pusat - 3 * SR); hi = min(len(y) - SR, pusat + 3 * SR)
        rms = [(float(np.sqrt(np.mean(y[i:i + win] ** 2))), i) for i in range(lo, hi - win, win // 4)]; batas.append(min(rms)[1] + win // 2)
    batas.append(len(y)); return [y[batas[i]:batas[i + 1]] for i in range(len(batas) - 1)]
# ---- FASE A0: audio -> segmen + LID (fitur dasar) ----
SEG = [None] * len(names); INFO = {}
for i, n in enumerate(names):
    y, _ = librosa.load(str(DATA / 'clips' / n), sr=SR, mono=True); y = y.astype(np.float32)
    if len(y) < 1600: y = np.pad(y, (0, 1600 - len(y)))
    segs = potong(y); SEG[i] = segs
    with torch.inference_mode():
        hs = [fitur_encoder(m, torch.from_numpy(seg).to(dev)) for seg in segs]
    kode, prob = LIDD.prediksi(hs); nama_ds = RUTE[kode]
    k2 = sorted(prob, key=prob.get)[-2]; alt = (prob[kode] < LID_THR and RUTE[k2] == nama_ds)
    INFO[i] = dict(kode=kode, k2=k2, ds=nama_ds, alt=alt, nseg=len(segs))
    del hs
    if (i + 1) % 50 == 0 or i + 1 == len(names): log(f'A0 {i + 1}/{len(names)}')
torch.cuda.empty_cache() if dev == 'cuda' else None
def pilih_skor(kand):
    t0, s0 = kand[0]; n0 = max(1, len(t0)); bt, bs = t0, s0
    for t, s in kand[1:]:
        if 0.7 * n0 <= len(t) <= 1.4 * n0 and s > bs: bt, bs = t, s
    return bt
def jalankan_seed(si):
    """Kembalikan (dict klip->teks pra-pasca, dict klip->skor) utk benih ke-si."""
    ENC = encoder_lora(m, str(LORAS[si] / 'lora.safetensors'), log)
    DS = DecSet_muat(str(DECS[si] / 'decoder.safetensors'))
    rek = []
    for i, n in enumerate(names):
        f = INFO[i]; segs = SEG[i]
        with torch.inference_mode():
            hs = [fitur_encoder_dgn(ENC, m, torch.from_numpy(seg).to(dev)) for seg in segs]
        for j, (seg, h) in enumerate(zip(segs, hs)):
            mx = min(1024, int(60 + len(seg) / SR * 24)); hc = h.to('cpu')
            rek.append(dict(klip=i, seg=j, ds=f['ds'], lang=LID[f['kode']], h=hc, mx=mx, alt=0))
            if f['alt']: rek.append(dict(klip=i, seg=j, ds=f['ds'], lang=LID[f['k2']], h=hc, mx=mx, alt=1))
        del hs
        if (i + 1) % 100 == 0: log(f'B{si} fitur {i + 1}/{len(names)}')
    del ENC
    torch.cuda.empty_cache() if dev == 'cuda' else None
    teks = {}; skor = {}
    def dekode_batch(grup):
        pres = [DS.prefix(r['h'].to(dev), r['lang']) for r in grup]; mxs = [r['mx'] for r in grup]
        G = dekode.greedy_batch(DS, pres, mxs)
        for (t, sk), r in zip(G, grup): teks[(r['klip'], r['seg'], r['alt'])] = sp.decode(t); skor[(r['klip'], r['seg'], r['alt'])] = sk
        if SAMP_N > 0:
            ix = [i for i, r in enumerate(grup) if not r['alt']]
            if ix:
                SM = dekode.sample_batch(DS, [pres[i] for i in ix], [mxs[i] for i in ix],
                    [[dekode.seed_klip(names[grup[i]['klip']], grup[i]['seg'], j, SAMP_SEED + si) for j in range(SAMP_N)] for i in ix],
                    n=SAMP_N, eps=SAMP_EPS, temp=SAMP_T)
                for sm, i in zip(SM, ix):
                    r = grup[i]; tg, sg = G[i]; t = pilih_skor([(tg, sg)] + list(sm)); teks[(r['klip'], r['seg'], r['alt'])] = sp.decode(t); skor[(r['klip'], r['seg'], r['alt'])] = sg
    grup = sorted(rek, key=lambda r: r['h'].shape[1]); b = []; fr = 0
    for r in grup:
        if b and (len(b) >= BATCH or (fr + r['h'].shape[1]) * (len(b) + 1) > FRAME_BUDGET): dekode_batch(b); b = []; fr = 0
        b.append(r); fr = max(fr, r['h'].shape[1])
    if b: dekode_batch(b)
    hasil = {}; hsl_skor = {}
    for i in range(len(names)):
        f = INFO[i]; t = [teks[(i, j, 0)] for j in range(f['nseg'])]; s = sum(skor[(i, j, 0)] for j in range(f['nseg']))
        if f['alt']:
            t2 = [teks[(i, j, 1)] for j in range(f['nseg'])]; s2 = sum(skor[(i, j, 1)] for j in range(f['nseg']))
            n1, n2 = len(' '.join(t).split()), len(' '.join(t2).split())
            if s2 > s and 0.7 * max(1, n1) <= n2 <= 1.4 * max(1, n1): t, s = t2, s2
        hasil[i] = ' '.join(t).replace('\t', ' ').replace('\n', ' ').strip(); hsl_skor[i] = s
    return hasil, hsl_skor
def DecSet_muat(path):
    from rute import DecSet; return DecSet.muat(cfg, path, dev, DT)
TEKS = []; SKOR = []
for si in range(len(LORAS)):
    t, s = jalankan_seed(si); TEKS.append(t); SKOR.append(s); log(f'benih {si + 1}/{len(LORAS)} selesai')
# v13 (29 Sep): anggota CTC-7B + KenLM (models/ctc/) dgn bobot ctc.json 'bobot' — diukur di instrumen fold-penutur sbg anggota ke-4 w=1,5 (RENCANA-V29 amandemen 1).
CTCD = MODELS / 'ctc'; CTCT = None; B_CTC = 0.0
if (CTCD / 'ctc.json').exists():
    import ctc_lm; B_CTC = float(json.load(open(CTCD / 'ctc.json'))['bobot'])
    if dev == 'cuda': torch.cuda.empty_cache()
    CTCT = ctc_lm.jalankan(CTCD, [np.concatenate(SEG[i]) for i in range(len(names))], dev, log); log(f'anggota CTC selesai | bobot {B_CTC}')
rows = []
for i, n in enumerate(names):
    # v12: tiap anggota dirapikan SEBELUM ROVER persis spt instrumen ukur (uji_ens.py): potong_ulang → selaraskan → normalize_text resmi.
    #   Tanpa ini anggota non-SELARAS ('pos') dan SELARAS ('pues') terhitung kata berbeda saat voting. Netral skor (skorer menormalisasi sama).
    hs = [normalize_text(selaraskan(potong_ulang(TEKS[si][i]))) for si in range(len(LORAS))]
    # v12 (21 Sep): pivot TETAP = anggota ROVER_PIVOT (dekode.json 'rover_pivot'); -1 = perilaku v11 (skor akustik terbaik).
    #   Instrumen bersih mengukur pivot-0 (anggota SELARAS); skor antar-decoder beresep beda tak sebanding.
    pivot = ROVER_PIVOT if ROVER_PIVOT >= 0 else int(np.argmax([SKOR[si][i] for si in range(len(LORAS))]))
    bb = [1.0] * len(hs)
    if CTCT is not None: hs.append(normalize_text(selaraskan(potong_ulang(CTCT[i])))); bb.append(B_CTC)   # v13: pemilih CTC (dirapikan sama spt anggota LLM)
    gab = rover(hs, bobot=bb, pivot=pivot) if len(hs) > 1 else hs[0]
    rows.append((n, pasca.rapikan(terapkan(gab), LEKS)))
def tulis(p):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'w', newline='', encoding='utf-8') as f: w = csv.writer(f); w.writerow(['audio_filename', 'transcript']); w.writerows(rows)
    return p
try: out = tulis(OUT)
except PermissionError: out = tulis(SRC / 'submission.csv')
log(f'wrote {len(rows)} rows')
