#!/usr/bin/env python3
"""Data latih WHISPER-FT (27 Sep): jendela Bangor 2–28 dtk (maks 29,5 = batas jendela Whisper 30 dtk), dipotong HANYA di celah bersih (logika pemotong
= jobs/r3_es/bangun_qwen.py yang teruji; bedanya hanya target durasi), 48 sesi non-VAL (8 sesi VAL DIKELUARKAN = sama dgn r3/Omni ⇒ dev & VAL tetap bersih).
Tiap jendela: <id>.wav mono 16 kHz + baris jsonl {audio, ref, seg:[[t0,t1,teks],...] (waktu RELATIF jendela, utk target berstempel waktu), tag, duration}.
Teks = ujaran dalam jendela urut waktu mulai (sama dgn target Qwen r3 ⇒ konvensi sama). RESUME/skip-done per jendela. DENYUT per sesi.
--kering = tanpa audio (uji logika). Pakai: bangun_whisper.py --ujaran --audio --out [--kering]"""
import argparse, collections, csv, json, os, random, subprocess, zlib
VAL = {'herring1', 'maria1', 'maria2', 'maria16', 'maria18', 'maria19', 'sastre1', 'zeledon1'}
ap = argparse.ArgumentParser(); [ap.add_argument(f'--{k}', required=True) for k in ('ujaran', 'audio', 'out')]
ap.add_argument('--kering', action='store_true'); ap.add_argument('--min_sesi', type=int, default=40)
# 28 Sep (Parakeet-FT r2): --maks/--tmin/--tmax = jendela lebih panjang (pola r3 15–40 dtk) — bawaan = perilaku Whisper-FT persis
ap.add_argument('--maks', type=float, default=29.5); ap.add_argument('--tmin', type=float, default=2.0); ap.add_argument('--tmax', type=float, default=28.0); a = ap.parse_args()
MAKS = a.maks
U = collections.defaultdict(list)
for s, spk, t0, t1, txt in csv.reader(open(a.ujaran, encoding='utf-8'), delimiter='\t'):
    if txt.strip() and s not in VAL: U[s].append((int(t0) / 1000, int(t1) / 1000, spk, ' '.join(txt.split())))
aud = {}
if a.kering: aud = {s: '' for s in U}
else:
    for root, _, fs in os.walk(a.audio):
        for f in fs:
            st, ext = os.path.splitext(f)
            if ext.lower() in ('.mp3', '.wav', '.flac', '.m4a') and st in U: aud[st] = os.path.join(root, f)
print(f'sesi non-VAL {len(U)} · audio {len(aud)}', flush=True); assert len(aud) >= a.min_sesi, 'audio sesi kurang'
os.makedirs(os.path.join(a.out, 'wav'), exist_ok=True); jl = os.path.join(a.out, 'train_whisper.jsonl')
sudah = {json.loads(l)['audio'] for l in open(jl)} if os.path.exists(jl) else set()
n = dur = buang = 0
with open(jl, 'a', encoding='utf-8') as fo:
    for s in sorted(aud):
        u = sorted(U[s]); rnd = random.Random(zlib.crc32(s.encode())); i = 0; k = 0
        while i < len(u):
            target = rnd.uniform(a.tmin, a.tmax); mulai = max(0.0, u[i][0] - 0.2); j = i; maxend = u[i][1]
            while j + 1 < len(u):
                boleh = u[j + 1][0] >= maxend
                if boleh and maxend - mulai >= target: break
                if u[j + 1][1] - mulai > MAKS - 0.2 and boleh: break
                j += 1; maxend = max(maxend, u[j][1])
            akhir = min(maxend + 0.2, mulai + MAKS)
            if 1.0 <= akhir - mulai and maxend - mulai <= MAKS:
                wav = os.path.join(a.out, 'wav', f'{s}_{k:04d}.wav'); k += 1
                if wav not in sudah:
                    if not a.kering and not os.path.exists(wav):
                        subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-ss', f'{mulai:.3f}', '-to', f'{akhir:.3f}', '-i', aud[s], '-ac', '1', '-ar', '16000', wav], check=True)
                    seg = [[round(max(0.0, x[0] - mulai), 2), round(min(akhir - mulai, x[1] - mulai), 2), x[3]] for x in u[i:j + 1]]
                    teks = ' '.join(x[3] for x in u[i:j + 1])
                    fo.write(json.dumps({'audio': wav, 'ref': teks, 'seg': seg, 'tag': 'bangor', 'duration': round(akhir - mulai, 2)}, ensure_ascii=False) + '\n')
                n += 1; dur += akhir - mulai
            else:
                buang += 1   # satu ujaran tumpang > 29,5 dtk (tak muat jendela Whisper) — dibuang, dicatat
            i = j + 1
        print(f'DENYUT sesi {s}: {k} jendela', flush=True)
print(f'SELESAI jendela {n} · {dur/3600:.1f} jam · rata {dur/max(1,n):.1f} dtk · dibuang (>29,5 dtk) {buang}', flush=True)
