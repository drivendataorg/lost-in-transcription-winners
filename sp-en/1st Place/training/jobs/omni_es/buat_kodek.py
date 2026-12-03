#!/usr/bin/env python3
"""Buat salinan BERKODEK dari tiap jendela latih Bangor (kolom `audio_aug` skema sft_qwen) supaya latihan melihat
artefak kodek yang sama dengan set uji. HANYA statistik yang dicetak — tak pernah isi transkrip.
DOKCEK (diukur 23 Sep, bukan dugaan):
  klip devset  : `ffprobe` → mp3, 48000 Hz, mono, **64000 bps** (halaman dataset: direkam sebagai nota suara WhatsApp,
                 yaitu Opus, lalu didistribusikan ulang sebagai mp3 64k ⇒ audio uji melewati DUA kodek lossy);
  audio Bangor : pcm_s16le, 16000 Hz, mono (BERSIH, nol kodek).
  `sft_qwen.py` baris 106 sudah punya cabang `f.get("audio_aug")` + peluang `--p_opus`, TETAPI `bangun_qwen.py` tidak pernah
  menulis kolom `audio_aug` ⇒ cabang itu TAK PERNAH AKTIF di run mana pun (r2/r3/r4). Jadi ini tuas yang belum dibelanjakan.
RANTAI yang ditiru: wav 16k → Opus 24k (VoIP, 16 kHz) → mp3 64k 48 kHz → wav 16k mono.
RESUME: berkas aug yang sudah ada & tak nol bita dilewati. DENYUT tiap 200 berkas. Kegagalan ffmpeg = GAGAL nyaring.
Pakai: buat_kodek.py --manifest <train_panjang.jsonl> --out <manifest_baru.jsonl> --dir <dir_aug> [--jobs N]"""
import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys

ap = argparse.ArgumentParser()
ap.add_argument('--manifest', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--dir', required=True)
ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 4) - 1))
ap.add_argument('--opus_bps', default='24k')
ap.add_argument('--mp3_bps', default='64k')
a = ap.parse_args()
os.makedirs(a.dir, exist_ok=True)


def satu(t):
    src, dst = t
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return (dst, 'lewat')
    tmp1, tmp2 = dst + '.opus', dst + '.mp3'
    langkah = [
        ['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', src, '-c:a', 'libopus',
         '-b:a', a.opus_bps, '-ar', '16000', '-ac', '1', '-application', 'voip', tmp1],
        ['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', tmp1, '-c:a', 'libmp3lame',
         '-b:a', a.mp3_bps, '-ar', '48000', '-ac', '1', tmp2],
        ['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', tmp2, '-ac', '1', '-ar', '16000',
         '-sample_fmt', 's16', dst],
    ]
    for cmd in langkah:
        p = subprocess.run(cmd, capture_output=True)
        if p.returncode != 0:
            return (dst, 'GAGAL:' + (p.stderr or b'').decode(errors='replace')[-120:])
    for t2 in (tmp1, tmp2):
        if os.path.exists(t2):
            os.remove(t2)
    if not os.path.exists(dst) or os.path.getsize(dst) == 0:
        return (dst, 'GAGAL:keluaran kosong')
    return (dst, 'buat')


rows = [json.loads(l) for l in open(a.manifest, encoding='utf-8') if l.strip()]
if not rows:
    print('GAGAL: manifest kosong')
    sys.exit(2)
tugas = []
for r in rows:
    if 'audio' not in r:
        print('GAGAL: baris tanpa kolom audio')
        sys.exit(2)
    # 30 Sep (Omni U13): nama UNIK dari hash jalur lengkap — Bangor & sintetis bisa ber-basename sama
    import hashlib
    dst = os.path.join(a.dir, hashlib.md5(r['audio'].encode()).hexdigest()[:16] + '_' + os.path.splitext(os.path.basename(r['audio']))[0] + '_kodek.wav')
    tugas.append((r['audio'], dst))
print(f'jendela {len(tugas)} · rantai wav→opus {a.opus_bps}→mp3 {a.mp3_bps}→wav 16k · {a.jobs} proses', flush=True)

hasil, buat, lewat, gagal = {}, 0, 0, []
with mp.get_context('fork').Pool(a.jobs) as pool:
    for i, (dst, st) in enumerate(pool.imap_unordered(satu, tugas, chunksize=8), 1):
        hasil[dst] = st
        if st == 'buat':
            buat += 1
        elif st == 'lewat':
            lewat += 1
        else:
            gagal.append((dst, st))
        if i % 200 == 0:
            print(f'  DENYUT {i}/{len(tugas)} (buat {buat} · lewat {lewat} · gagal {len(gagal)})', flush=True)
if gagal:
    for d, s in gagal[:5]:
        print(f'  {os.path.basename(d)}: {s}')
    print(f'GAGAL: {len(gagal)} berkas kodek tidak terbentuk')
    sys.exit(3)

import soundfile as sf   # noqa: E402  (hanya dipakai di gerbang akhir)
langkah = max(1, len(tugas) // 20)
buruk = 0
for _, dst in tugas[::langkah][:20]:
    info = sf.info(dst)
    if info.samplerate != 16000 or info.channels != 1:
        buruk += 1
        print(f'  SALAH FORMAT sr={info.samplerate} ch={info.channels}: {os.path.basename(dst)}')
if buruk:
    print('GAGAL: berkas kodek bukan 16 kHz mono')
    sys.exit(4)

tmp = a.out + '.tmp'
with open(tmp, 'w', encoding='utf-8') as fo:
    for r, (_, dst) in zip(rows, tugas):
        r = dict(r)
        r['audio_aug'] = dst
        fo.write(json.dumps(r, ensure_ascii=False) + '\n')
os.replace(tmp, a.out)
n = sum(1 for l in open(a.out, encoding='utf-8') if l.strip())
if n != len(rows):
    print(f'GAGAL: tertulis {n} != {len(rows)}')
    sys.exit(5)
byt_asli = sum(os.path.getsize(s) for s, _ in tugas if os.path.exists(s))
byt_aug = sum(os.path.getsize(d) for _, d in tugas)
print(f'SELESAI kodek: n={n} (buat {buat} · lewat {lewat}) · bita asli {byt_asli/1e9:.2f} GB · aug {byt_aug/1e9:.2f} GB '
      f'· manifest → {a.out}', flush=True)
