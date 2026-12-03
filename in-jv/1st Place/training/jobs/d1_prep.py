"""d1_prep.py — susun jsonl latih varian 0 di VM. Input: manifest teks (v2/data/manifest/*.jsonl, ikut job.tgz), indeks audio mentah ($LIT_DATA/raw).
Kerja: (1) konversi tiap audio → $LIT_DATA/wav/<sumber>/<id>.wav 16 kHz mono (ffmpeg; skip bila ada = resume), (2) durasi via soundfile, (3) varian kodek Opus
(ffmpeg libopus 12–24 kbps → wav) untuk sebagian klip sumber Jawa (seed) → $LIT_DATA/wav_opus/…, (4) jsonl: train_foldA/B/full, dev_foldA/B (A: uji convo 2, B: uji convo 5),
target 'language TAG<asr_text>TEKS', dev-latih diulang ×5. DENYUT tiap 500 berkas. Tanpa fallback: audio hilang → gagal nyaring (kecuali --lanjut-tanpa N untuk toleransi kecil yang dicatat)."""
import argparse, json, os, random, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument('--manifest', required=True); ap.add_argument('--raw', default=None); ap.add_argument('--out', default=None)   # defaults: $LIT_DATA/raw and $LIT_DATA (was the VM data disk)
ap.add_argument('--limit', type=int, default=0); ap.add_argument('--jobs', type=int, default=8); ap.add_argument('--opus-frac', type=float, default=0.3); ap.add_argument('--dev-ulang', type=int, default=5)
ap.add_argument('--maks-dtk', type=float, default=40.0); ap.add_argument('--toleransi-hilang', type=int, default=20)
a = ap.parse_args(); rng = random.Random(20260827)
if a.raw is None or a.out is None:
    if not os.environ.get('LIT_DATA'): sys.exit('LIT_DATA is not set: pass --raw/--out or export LIT_DATA (working folder of the jobs)')
    a.raw = a.raw or os.path.join(os.environ['LIT_DATA'], 'raw'); a.out = a.out or os.environ['LIT_DATA']
import soundfile as sf, threading
# 12 Sep 2026 — berkas yang TETAP tak terbaca sesudah konversi ulang DIBUANG dan DIHITUNG, bukan
# mematikan seluruh persiapan. Bukti: d1_prep 20260912T1130d1 mati oleh SATU berkas
# ($LIT_DATA/wav/jember/1_00352_00353.wav, LibsndfileError) di tengah 42 ribu baris, setelah ±25 menit kerja.
# Tetap gagal-nyaring: jumlah buangan diperiksa terhadap toleransi di akhir dan contohnya dicetak.
BUANG = []; _LK = threading.Lock()
# --- indeks audio mentah: basename → path (find sekali) ---
t0 = time.time(); idx = {}
for root, _, files in os.walk(a.raw):
    for f in files:
        if f.lower().endswith(('.wav', '.flac', '.mp3')): idx.setdefault(f, os.path.join(root, f))
print(f'indeks mentah: {len(idx)} berkas ({time.time()-t0:.0f} dtk)', flush=True)
rows = []
for src in ('dev', 'jember', 'slr35', 'slr41', 'cv_jv', 'cv_id', 'sintetis'):   # v5: +sintetis (VoxCPM2 QC-lolos); slr35/cv_id kini versi 24rb/8rb
    p = Path(a.manifest) / f'{src}.jsonl'
    if src == 'sintetis' and not p.exists():
        print('sintetis: manifest TIDAK ADA -> campuran TANPA sintetis (probe bersih)', flush=True); continue
    assert p.exists(), f'manifest {p} hilang'
    r = [json.loads(l) for l in open(p, encoding='utf-8')]
    if a.limit: r = r[:max(3, a.limit // 6)]
    rows += r
print(f'baris manifest: {len(rows)}', flush=True)
hilang = [r for r in rows if os.path.basename(r['audio']) not in idx]
if hilang:
    print(f'AUDIO HILANG {len(hilang)}: ' + ', '.join(r['audio'] for r in hilang[:10]), flush=True)
    assert len(hilang) <= a.toleransi_hilang, f'audio hilang {len(hilang)} > toleransi {a.toleransi_hilang}'
    rows = [r for r in rows if os.path.basename(r['audio']) in idx]
# --- konversi wav 16k (resume: skip bila ada & valid) ---
def conv(r):
    src = idx[os.path.basename(r['audio'])]; dst = Path(a.out) / 'wav' / r['sumber'] / f"{r['id']}.wav"; dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or dst.stat().st_size < 1000:
        subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', src, '-ac', '1', '-ar', '16000', '-sample_fmt', 's16', str(dst)], check=True)
    try:
        info = sf.info(str(dst))
    except Exception:   # 31 Agu: wav korup transien (insiden 100929 'Format not recognised') → konversi ulang SEKALI; masih rusak = gagal nyaring dgn nama berkas
        print(f'WAV KORUP, konversi ulang: {dst}', flush=True)
        dst.unlink(missing_ok=True)
        subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', src, '-ac', '1', '-ar', '16000', '-sample_fmt', 's16', str(dst)], check=True)
        try:
            info = sf.info(str(dst))
        except Exception as e2:   # masih rusak sesudah konversi ulang → buang + hitung (lihat BUANG di atas)
            with _LK:
                BUANG.append((r['id'], r['sumber'], str(e2)[:100]))
            return None, 0
    return str(dst), int(round(info.frames / info.samplerate * 1000))
def opus(r):
    src = Path(a.out) / 'wav' / r['sumber'] / f"{r['id']}.wav"; dst = Path(a.out) / 'wav_opus' / r['sumber'] / f"{r['id']}.wav"; dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1000: return str(dst)
    kbps = rng.choice([12, 16, 20, 24]); tmp = str(dst) + '.opus'
    subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', str(src), '-c:a', 'libopus', '-b:a', f'{kbps}k', '-ar', '16000', tmp], check=True)
    subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', tmp, '-ac', '1', '-ar', '16000', '-sample_fmt', 's16', str(dst)], check=True); os.remove(tmp); return str(dst)
n = 0; t0 = time.time()
with ThreadPoolExecutor(a.jobs) as ex:
    for r, (path, ms) in zip(rows, ex.map(conv, rows)):
        r['wav'] = path; r['dur_ms'] = ms; n += 1
        if n % 500 == 0: print(f'DENYUT konversi {n}/{len(rows)} {time.time()-t0:.0f} dtk', flush=True)
print(f'konversi selesai {n} ({time.time()-t0:.0f} dtk)', flush=True)
TB = len(BUANG)
if TB:
    print(f'BUANG tak-terbaca: {TB} berkas dari {len(rows)} — contoh: {BUANG[:8]}', flush=True)
assert TB <= max(50, len(rows) // 500), f'buangan {TB} melewati toleransi — berhenti, jangan lanjut dgn data bolong'
rows = [r for r in rows if r.get('wav')]
print(f'baris sah sesudah buang: {len(rows)}', flush=True)
pilih = [r for r in rows if r['sumber'] in ('jember', 'slr35', 'slr41', 'cv_jv') and rng.random() < a.opus_frac]
with ThreadPoolExecutor(a.jobs) as ex:
    for k, (r, p) in enumerate(zip(pilih, ex.map(opus, pilih)), 1):
        r['wav_opus'] = p
        if k % 500 == 0: print(f'DENYUT opus {k}/{len(pilih)}', flush=True)
print(f'opus selesai {len(pilih)}', flush=True)
# --- saring durasi & susun ---
ok = [r for r in rows if 500 <= r['dur_ms'] <= a.maks_dtk * 1000 and r['text'].strip()]
print(f'lolos saring durasi/teks: {len(ok)}/{len(rows)}', flush=True)
def baris(r): return {'id': r['id'], 'sumber': r['sumber'], 'audio': r['wav'], 'audio_aug': r.get('wav_opus'), 'text': f"language {r['tag']}<asr_text>{r['text'].strip()}", 'prompt': '', 'duration': r['dur_ms'], 'ref': r['text'].strip(), 'tag': r['tag'], 'convo': r.get('convo'), 'speaker': r.get('speaker')}
dev = [r for r in ok if r['sumber'] == 'dev']; lain = [r for r in ok if r['sumber'] != 'dev']
def tulis(nama, rs):
    p = Path(a.out) / 'manifest' / f'{nama}.jsonl'; p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'w', encoding='utf-8') as f:
        for r in rs: f.write(json.dumps(baris(r), ensure_ascii=False) + '\n')
    jam = sum(r['dur_ms'] for r in rs) / 3.6e6; print(f'{nama}: {len(rs)} baris, {jam:.2f} jam', flush=True); return len(rs), round(jam, 2)
stats = {}
for fold, uji_convo in (('A', '2'), ('B', '5')):
    dev_latih = [r for r in dev if r['convo'] != uji_convo] * a.dev_ulang; dev_uji = [r for r in dev if r['convo'] == uji_convo]
    tr = lain + dev_latih; rng.shuffle(tr); stats[f'train_fold{fold}'] = tulis(f'train_fold{fold}', tr); stats[f'dev_fold{fold}'] = tulis(f'dev_fold{fold}', dev_uji)
tr = lain + dev * a.dev_ulang; rng.shuffle(tr); stats['train_full'] = tulis('train_full', tr); stats['dev_all'] = tulis('dev_all', dev)
per = {}
for r in ok: per.setdefault(r['sumber'], [0, 0.0]); per[r['sumber']][0] += 1; per[r['sumber']][1] += r['dur_ms'] / 3.6e6
stats['per_sumber'] = {k: [v[0], round(v[1], 2)] for k, v in per.items()}; stats['opus'] = len(pilih); stats['hilang'] = len(hilang)
json.dump(stats, open(Path(a.out) / 'manifest' / 'STATS.json', 'w'), indent=1); print(json.dumps(stats), flush=True)
