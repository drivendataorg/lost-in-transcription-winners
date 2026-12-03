#!/usr/bin/env python3
"""Data latih r3 (22 Sep): jendela Bangor 15–40 dtk (maks 45) dipotong HANYA di celah bersih (pemotong vvdata_es/bangun.py yang teruji: 0 segmen di luar
batas), 48 sesi non-VAL (8 sesi VAL = lengan kontigu/proksi20 & VAL r1/r2 → DIKELUARKAN, tetap bersih). Tiap jendela: <id>.wav mono 16 kHz + baris jsonl
{audio, text:'language English<asr_text>'+teks, prompt:'', ref, tag:'bangor_panjang', duration} = skema sft_es (sft_qwen.py). Teks = ujaran dalam jendela
urut waktu mulai. RESUME/skip-done per jendela. DENYUT per sesi. --kering = tanpa audio (uji logika). Pakai: bangun_qwen.py --ujaran --audio --out [--kering]"""
import argparse, collections, csv, json, os, random, subprocess, zlib
VAL = {'herring1', 'maria1', 'maria2', 'maria16', 'maria18', 'maria19', 'sastre1', 'zeledon1'}
ap = argparse.ArgumentParser(); [ap.add_argument(f'--{k}', required=True) for k in ('ujaran', 'audio', 'out')]
ap.add_argument('--kering', action='store_true'); ap.add_argument('--min_sesi', type=int, default=40)
# 28 Sep: opsi --lang_tsv dari harness tag_bahasa_bangor ⇒ tiap jendela diberi jumlah kata es dan en serta label bahasa: Spanish bila ≥90 %, English bila ≤10 %, None bila campur; tanpa opsi = perilaku lama
ap.add_argument('--lang_tsv', default=''); a = ap.parse_args()
LG = {(r[0], r[2], r[3]): (float(r[4]), float(r[5])) for r in csv.reader(open(a.lang_tsv, encoding='utf-8'), delimiter='\t')} if a.lang_tsv else None
U = collections.defaultdict(list)
for s, spk, t0, t1, txt in csv.reader(open(a.ujaran, encoding='utf-8'), delimiter='\t'):
    if txt.strip() and s not in VAL: U[s].append((int(t0) / 1000, int(t1) / 1000, spk, ' '.join(txt.split())) + ((LG[(s, t0, t1)] if LG else (0, 0)),))
aud = {}
if a.kering: aud = {s: '' for s in U}
else:
    for root, _, fs in os.walk(a.audio):
        for f in fs:
            st, ext = os.path.splitext(f)
            if ext.lower() in ('.mp3', '.wav', '.flac', '.m4a') and st in U: aud[st] = os.path.join(root, f)
print(f'sesi non-VAL {len(U)} · audio {len(aud)}', flush=True); assert len(aud) >= a.min_sesi, 'audio sesi kurang'
os.makedirs(os.path.join(a.out, 'wav'), exist_ok=True); jl = os.path.join(a.out, 'train_panjang.jsonl')
sudah = {json.loads(l)['audio'] for l in open(jl)} if os.path.exists(jl) else set()
n = dur = 0; STAT = collections.Counter()
with open(jl, 'a', encoding='utf-8') as fo:
    for s in sorted(aud):
        u = sorted(U[s]); rnd = random.Random(zlib.crc32(s.encode())); i = 0; k = 0
        while i < len(u):
            target = rnd.uniform(15, 40); mulai = max(0.0, u[i][0] - 0.2); j = i; maxend = u[i][1]
            while j + 1 < len(u):
                boleh = u[j + 1][0] >= maxend
                if boleh and maxend - mulai >= target: break
                if u[j + 1][1] - mulai > 45 and boleh: break
                j += 1; maxend = max(maxend, u[j][1])
            akhir = maxend + 0.2
            if 8 <= akhir - mulai <= 50:
                wav = os.path.join(a.out, 'wav', f'{s}_{k:04d}.wav'); k += 1
                if wav not in sudah:
                    if not a.kering and not os.path.exists(wav):
                        subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-ss', f'{mulai:.3f}', '-to', f'{akhir:.3f}', '-i', aud[s], '-ac', '1', '-ar', '16000', wav], check=True)
                    teks = ' '.join(x[3] for x in u[i:j + 1])
                    rec = {'audio': wav, 'text': 'language English<asr_text>' + teks, 'prompt': '', 'ref': teks, 'tag': 'bangor_panjang', 'duration': round(akhir - mulai, 2)}
                    if LG is not None:
                        es = sum(x[4][0] for x in u[i:j + 1]); en = sum(x[4][1] for x in u[i:j + 1]); f = es / (es + en) if es + en else 0.5
                        rec.update(n_es=es, n_en=en, lang='Spanish' if f >= 0.9 else 'English' if f <= 0.1 else 'None'); STAT[rec['lang']] += 1
                    fo.write(json.dumps(rec, ensure_ascii=False) + '\n')
                n += 1; dur += akhir - mulai
            i = j + 1
        print(f'DENYUT sesi {s}: {k} jendela', flush=True)
print(f'SELESAI jendela {n} · {dur/3600:.1f} jam · rata {dur/max(1,n):.1f} dtk' + (f' · tag {dict(STAT)}' if LG is not None else ''), flush=True)
