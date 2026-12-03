"""Cache keluaran encoder omniASR 7B (BEKU; pra-proyeksi 2048-d, bf16, 50 fps) utk latih decoder.
Sumber: parquet ds_campur J3 (corpus slr92→azz, tetelancingo→nhi; split train/dev) + dev337 wav (lang dari dev_metadata.tsv).
Keluaran: <out>/<set>_<shard>.safetensors (kunci = nama klip → [S,2048] bf16) + <out>/index.tsv (nama, set, corpus, lang, n_frame, dur, shard, teks_target).
Resume / skip-done per shard: shard yang sudah tercatat di index.tsv dilewati (tulis tmp → rename → catat).
Gerbang fidelitas: batch berpadding+attention_mask vs tunggal pada 8 klip → jumlah frame sama & cos≥0.995; bila gagal → batch=1.
DENYUT tiap shard: klip, jam audio, RTF, sisa."""
import argparse, os, io, csv, json, time, sys, unicodedata, re, math
import numpy as np, torch, torch.nn.functional as F, soundfile as sf
import pyarrow.dataset as pds
from safetensors.torch import save_file
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from omni_hf import muat
from konvensi import terapkan
LANG = {'slr92': 104, 'tetelancingo': 1069, 'azz': 104, 'nhw': 1073, 'nhi': 1069}
PUNKT = re.compile(r'[.,;:!?¿¡"«»()\[\]—–…]')
ELIPSIS = False; SELARAS = False   # 9 Sep: konvensi v2 — '...' kata terpotong dipertahankan (dinilai resmi); selaraskan = ejaan pinjaman/n' SLR92 → konvensi lomba
def teks_target(t, korpus=''):
    t = unicodedata.normalize('NFC', t).lower().replace('…', '...')
    if ELIPSIS: t = re.sub(r'\.{3,}', '\x00', t)
    t = PUNKT.sub(' ', t)
    if ELIPSIS: t = re.sub(r'(^|\s)\x00+', ' ', re.sub(r'\x00+', '\x00', t)).replace('\x00', '...')
    t = re.sub(r'\s+', ' ', t).strip(); t = re.sub(r'\s+', ' ', terapkan(t)).strip()
    if SELARAS and korpus == 'slr92':
        from konvensi_slr import selaraskan; t = selaraskan(t)
    return t
def log(*a): print(time.strftime('[%H:%M:%S]'), *a, flush=True)

@torch.inference_mode()
def enc_batch(m, wavs):
    """wavs: list np.float32 16k → list tensor [S_i, 2048] bf16 CPU (pra-proyeksi). layer_norm per ujaran SEBELUM padding (= embed_audio)."""
    lens = [len(w) for w in wavs]; T = max(lens); B = len(wavs)
    x = torch.zeros(B, T, dtype=torch.float32)
    for i, w in enumerate(wavs):
        t = torch.from_numpy(w); x[i, :len(w)] = F.layer_norm(t, t.shape)
    x = x.to('cuda', torch.bfloat16)
    if B == 1: h = m.encoder(x).last_hidden_state
    else:
        mask = torch.zeros(B, T, dtype=torch.long)
        for i, l in enumerate(lens): mask[i, :l] = 1
        h = m.encoder(x, attention_mask=mask.cuda()).last_hidden_state
    fl = m.encoder._get_feat_extract_output_lengths(torch.tensor(lens)).tolist()
    return [h[i, :fl[i]].to('cpu', torch.bfloat16).contiguous() for i in range(B)]

def gerbang_fidelitas(m, items, dekode):
    """8 klip beragam panjang: batch (padding+mask) vs tunggal."""
    pilih = [items[int(k)] for k in np.linspace(0, len(items) - 1, 8)]
    wavs = [dekode(it) for it in pilih]
    tunggal = [enc_batch(m, [w])[0] for w in wavs]; batch = enc_batch(m, wavs)
    hasil = []
    for a, b in zip(tunggal, batch):
        if a.shape != b.shape: hasil.append((False, a.shape[0], b.shape[0], 0.0)); continue
        cos = F.cosine_similarity(a.float(), b.float(), dim=-1).mean().item(); hasil.append((cos >= 0.995, a.shape[0], b.shape[0], cos))
    ok = all(h[0] for h in hasil); log('fidelitas batch vs tunggal:', [(h[1], h[2], round(h[3], 4)) for h in hasil], '→', 'BATCH OK' if ok else 'GAGAL → batch=1')
    return ok, hasil

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--omni', required=True); ap.add_argument('--ds', required=True); ap.add_argument('--dev', required=True)
    ap.add_argument('--dev-meta', required=True); ap.add_argument('--out', required=True); ap.add_argument('--outk', required=True)
    ap.add_argument('--maks-jam', type=float, default=60.0, help='batas jam audio train (subset acak berbiji; 3 Sep: parquet J3 = 198 j, bukan 39 j)'); ap.add_argument('--semua-tet', action='store_true', help='semua klip tetelancingo ikut (yang di luar subset → set tetplus, shard terpisah)'); ap.add_argument('--elipsis', type=int, default=0); ap.add_argument('--selaras', type=int, default=0); ap.add_argument('--kapital', type=int, default=0); ap.add_argument('--replay-acak', type=int, default=0); ap.add_argument('--seed', type=int, default=7); ap.add_argument('--shard-klip', type=int, default=600); ap.add_argument('--batch-detik', type=float, default=240.0); ap.add_argument('--batch-maks', type=int, default=24)
    a = ap.parse_args()
    # 14 Nov 2026: k_ft_omni.sh (since 28-29 Sep) also passes --kapital/--replay-acak to this script; the cache stage was not run again after that,
    # so this script never had them. They are accepted for compatibility: --replay-acak only concerns the encoder stage (latih_encoder.py);
    # the cache keeps lower-cased targets, so --kapital other than 0 is refused rather than silently ignored.
    if a.kapital: raise SystemExit('--kapital 1 is not supported by cache_fitur.py (targets are lower-cased); use KAPITAL=0 for the cache stage')
    global ELIPSIS, SELARAS   # release fix (18 Nov 2026): without this the two flags only set locals and teks_target ignored them
    ELIPSIS = bool(a.elipsis); SELARAS = bool(a.selaras); print('KONVENSI elipsis', ELIPSIS, 'selaras', SELARAS, flush=True); os.makedirs(a.out, exist_ok=True); os.makedirs(a.outk, exist_ok=True)
    idx_path = os.path.join(a.out, 'index.tsv'); selesai = set()
    if os.path.exists(idx_path):
        for l in open(idx_path, encoding='utf-8'):
            p = l.rstrip('\n').split('\t')
            if len(p) >= 7: selesai.add(p[6])
        log('resume: shard selesai', len(selesai))
    # ---- daftar item ----
    items = []   # dict(nama, set, corpus, lang, n_samp, teks, src)  src: ('pq', bytes) | ('wav', path)
    dset = pds.dataset(os.path.join(a.ds, 'version=0'), format='parquet', partitioning='hive')
    n_pq = 0
    for bt in dset.to_batches(columns=['text', 'audio_bytes', 'corpus', 'split', 'audio_size'], batch_size=512):
        teks = bt.column('text').to_pylist(); corp = bt.column('corpus').to_pylist(); spl = bt.column('split').to_pylist(); siz = bt.column('audio_size').to_pylist(); ab = bt.column('audio_bytes')
        for j in range(bt.num_rows):
            corpus, split = corp[j], spl[j]; tt = teks_target(teks[j], corpus)
            if not tt: continue
            flac = ab[j].values.to_numpy(zero_copy_only=False).astype(np.int8).tobytes()   # list<int8> → bytes FLAC (parquet_campur.py: np.frombuffer(flac, int8))
            items.append(dict(nama=f'{corpus}_{split}_{n_pq:06d}', set='train' if split == 'train' else 'tettest', corpus=corpus, lang=LANG[corpus], n_samp=int(siz[j]), teks=tt, src=('pq', flac))); n_pq += 1
    dev_rows = list(csv.DictReader(open(a.dev_meta, encoding='utf-8'), delimiter='\t'))
    for r in dev_rows:
        k = os.path.splitext(r['audio_filename'])[0]; p = os.path.join(a.dev, k + '.wav'); info = sf.info(p)
        items.append(dict(nama=k, set='dev', corpus='dev_' + r['language'], lang=LANG[r['language']], n_samp=int(info.frames), teks=teks_target(r['transcript']), src=('wav', p)))
    jam = {s: sum(it['n_samp'] for it in items if it['set'] == s) / 16000 / 3600 for s in ('train', 'tettest', 'tetplus', 'dev')}
    log(f'item: {len(items)} | jam audio {json.dumps({k: round(v, 2) for k, v in jam.items()})}')
    if jam['train'] > a.maks_jam:   # subset acak berbiji (deterministik lintas resume) sampai batas jam
        tr = [it for it in items if it['set'] == 'train']; rng = np.random.RandomState(a.seed); rng.shuffle(tr); pilih = []; det = 0.0
        for it in tr:
            if det / 3600 >= a.maks_jam: break
            pilih.append(it); det += it['n_samp'] / 16000
        if a.semua_tet:
            ada = set(id(it) for it in pilih)
            for it in tr:
                if id(it) not in ada and it['corpus'] == 'tetelancingo': it['set'] = 'tetplus'; pilih.append(it)
            log(f'--semua-tet: tetplus {sum(1 for it in pilih if it["set"] == "tetplus")} klip')
        items = [it for it in items if it['set'] != 'train'] + pilih
        jam['train'] = det / 3600; log(f'SUBSET train: {len(pilih)} klip {jam["train"]:.2f} jam (batas {a.maks_jam} j, seed {a.seed})')
    def dekode(it):
        if it['src'][0] == 'pq': w, sr = sf.read(io.BytesIO(it['src'][1]), dtype='float32')
        else: w, sr = sf.read(it['src'][1], dtype='float32')
        if w.ndim > 1: w = w.mean(1)
        assert sr == 16000, (it['nama'], sr)
        if len(w) < 1600: w = np.pad(w, (0, 1600 - len(w)))
        return w.astype(np.float32)
    m = muat(a.omni, 'cuda', torch.bfloat16); log('model dimuat')
    ok_batch, fid = gerbang_fidelitas(m, [it for it in items if it['set'] == 'train'], dekode)
    json.dump({'batch_ok': ok_batch, 'fidelitas': fid, 'jam': jam, 'n_item': len(items)}, open(os.path.join(a.outk, 'cache_info.json'), 'w'), indent=1)
    # ---- shard: urut per set lalu panjang; shard N klip ----
    shards = []
    for s in ('dev', 'tettest', 'tetplus', 'train'):
        its = sorted([it for it in items if it['set'] == s], key=lambda it: it['n_samp'])
        for k in range(0, len(its), a.shard_klip): shards.append((f'{s}_{k // a.shard_klip:04d}', its[k:k + a.shard_klip]))
    t0 = time.time(); det_done = 0; det_total = sum(it['n_samp'] for it in items) / 16000; n_done = 0
    for si, (sid, its) in enumerate(shards):
        if sid in selesai: det_done += sum(it['n_samp'] for it in its) / 16000; n_done += len(its); continue
        ts = time.time(); tens = {}; meta = []
        i = 0
        while i < len(its):
            grp = [its[i]]; i += 1
            while i < len(its) and ok_batch and len(grp) < a.batch_maks and (len(grp) + 1) * its[i]['n_samp'] / 16000 <= a.batch_detik: grp.append(its[i]); i += 1
            feats = enc_batch(m, [dekode(it) for it in grp])
            for it, f in zip(grp, feats): tens[it['nama']] = f; meta.append((it, f.shape[0]))
        tmp = os.path.join(a.out, sid + '.tmp'); save_file(tens, tmp); os.replace(tmp, os.path.join(a.out, sid + '.safetensors'))
        with open(idx_path, 'a', encoding='utf-8') as o:
            for it, nf in meta: o.write('\t'.join([it['nama'], it['set'], it['corpus'], str(it['lang']), str(nf), f"{it['n_samp'] / 16000:.2f}", sid, it['teks']]) + '\n')
        det_s = sum(it['n_samp'] for it in its) / 16000; det_done += det_s; n_done += len(its); el = time.time() - t0; rtf = (time.time() - ts) / det_s
        log(f'DENYUT cache shard {si + 1}/{len(shards)} {sid} klip {n_done}/{len(items)} audio {det_done / 3600:.2f}/{det_total / 3600:.2f} jam rtf {rtf:.3f} elapsed {el / 60:.1f} mnt sisa ≈{(det_total - det_done) * rtf / 60:.0f} mnt')
    n_train = sum(1 for it in items if it['set'] == 'train'); n_dev = sum(1 for it in items if it['set'] == 'dev')
    assert n_dev == 337, n_dev
    log(f'CACHE-SELESAI klip={n_train} dev={n_dev} tettest={len(items) - n_train - n_dev} jam_train={jam["train"]:.2f}')

if __name__ == '__main__': main()
