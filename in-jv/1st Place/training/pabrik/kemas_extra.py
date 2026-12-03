#!/usr/bin/env python3
"""Kemas paket EXTRA (kontrak t0_varian0.sh) = tts_jateng + sintetis2 + sintetis3 shard-shard → <NAMA>_train.jsonl.
Pelajaran insiden RUNID 081602: skema HARUS identik 11 kolom tts_jateng (id, sumber, audio, audio_aug, text, prompt,
duration[ms int], ref, tag, convo, speaker); duration dihitung dari ukuran wav di header tar (stream, TANPA unduh ke
disk VPS; PCM16 mono 16k → (bytes-44)/32 ms); klip di luar 0,5–30 s dibuang (batas tts_jateng); validasi SEMUA baris.
Tar wav gabungan dibuat terpisah oleh job k2_gabung_extra.sh (CPU Verda), bukan di VPS.
Pakai: kemas_extra.py --nama jatengsin3 --sin2 manifest_sintetis2.jsonl=raw/sintetis2_wav_arsip.tar
        --sin3 raw/sintetis3_s0_manifest.jsonl=raw/sintetis3_s0_wav.tar [...] --keluar jatengsin3_train.jsonl [--unggah]
This release reads/writes the bucket keys as local files under $LIT_STORE (same keys, bucket name dropped) and writes
audio paths under $LIT_DATA/wav/ (was the data disk of the original VMs)."""
import argparse, json, os, random, shutil, subprocess, sys

ap = argparse.ArgumentParser()
ap.add_argument('--nama', required=True)
ap.add_argument('--sin2', default=None, help='manifest=tar (kunci B2 relatif lomba/v2/ atau path lokal utk manifest)')
ap.add_argument('--sin3', nargs='*', default=[], help='manifest=tar per shard (kunci B2 relatif lomba/v2/)')
ap.add_argument('--keluar', required=True); ap.add_argument('--unggah', action='store_true')
ap.add_argument('--seed', type=int, default=20260906)
# 6 Sep (paket u0a utk gerbang U0-A): paket TANPA tts_jateng (sudah ada di jatengsin3, EXTRA boleh beberapa nama), label sumber
# utk --sin3 bisa 'sintetis4', dan baris uji telinga (sumber_teks s0_*) dikecualikan — default lama tak berubah.
ap.add_argument('--tanpa-jateng', action='store_true', help='jangan sertakan baris tts_jateng (paket tambahan murni)')
ap.add_argument('--sumber-sin3', default='sintetis3', help="nilai kolom 'sumber' utk baris --sin3 (mis. sintetis4)")
ap.add_argument('--kecuali-teks-prefix', default=None, help="buang baris manifest yang sumber_teks-nya berawalan ini (mis. s0_)")
a = ap.parse_args()
STORE = os.environ.get('LIT_STORE') or sys.exit('LIT_STORE is not set (local folder that stands in for the bucket, see README)')
D = (os.environ.get('LIT_DATA') or sys.exit('LIT_DATA is not set (working folder of the training jobs, see README)')).rstrip('/')
B2 = os.path.join(STORE, 'lomba/v2')   # was lomba/v2 in the original runs' bucket
rng = random.Random(a.seed)

def b2_teks(kunci):
    p = f'{B2}/{kunci}'; assert os.path.isfile(p), kunci
    return open(p, encoding='utf-8').read()
def baca_manifest(src):
    isi = open(src, encoding='utf-8').read() if src.startswith('/') else b2_teks(src)
    return [json.loads(l) for l in isi.splitlines() if l.strip()]
def ukuran_wav_tar(kunci):
    """daftar isi tar → {basename: bytes} dari header (tanpa ekstrak)."""
    # 6 Sep 22:55 (tinjauan): rc diperiksa → tar terpotong = GAGAL NYARING, bukan klip dibuang diam-diam
    p = subprocess.Popen(['tar', '-tvf', f'{B2}/{kunci}'], stdout=subprocess.PIPE, text=True)
    uk = {}
    for l in p.stdout:
        f = l.split()
        if len(f) >= 6 and f[-1].endswith('.wav'): uk[f[-1].rsplit('/', 1)[-1][:-4]] = int(f[2])
    rc = p.wait(); assert rc == 0, f'tar rc={rc} (terpotong?): {kunci}'; assert uk, f'tar kosong/tak terbaca: {kunci}'
    return uk

rows = []
jt = [json.loads(l) for l in b2_teks('raw/tts_jateng_train.jsonl').splitlines() if l.strip()]
KUNCI = set(jt[0])   # skema 11 kolom SELALU dari tts_jateng, juga saat --tanpa-jateng
if not a.tanpa_jateng:
    for r in jt:
        r['audio'] = r['audio'].replace(f'{D}/wav/tts_jateng/', f'{D}/wav/{a.nama}/'); rows.append(r)
n_jt = len(rows); buang = []; n_kecuali = 0
terlihat = set(r['id'] for r in rows)
def tambah(manifest_src, tar_kunci, sumber):
    global n_kecuali
    man = baca_manifest(manifest_src); uk = ukuran_wav_tar(tar_kunci); n = 0; ganda = 0
    for m in man:
        if a.kecuali_teks_prefix and str(m.get('sumber_teks', '')).startswith(a.kecuali_teks_prefix): n_kecuali += 1; continue
        if m['id'] in terlihat: ganda += 1; continue   # id ganda lintas shard (sisa run pertama di volume) → simpan satu
        terlihat.add(m['id'])
        if m['id'] not in uk: buang.append((m['id'], 'tak-ada-di-tar')); continue
        ms = int(round((uk[m['id']] - 44) / 32))
        if not (500 <= ms <= 30000): buang.append((m['id'], ms)); continue
        teks = m['text'].strip(); tag = 'Indonesian' if rng.random() < 0.5 else 'None'
        rows.append({'id': m['id'], 'sumber': sumber, 'audio': f"{D}/wav/{a.nama}/{m['id']}.wav", 'audio_aug': None,
                     'text': f'language {tag}<asr_text>{teks}', 'prompt': '', 'duration': ms, 'ref': teks, 'tag': tag,
                     'convo': None, 'speaker': None}); n += 1
    n_tak_ada = sum(1 for _, al in buang if al == 'tak-ada-di-tar')
    assert n_tak_ada <= 0.02 * len(man) and len(uk) >= 0.98 * (len(man) - ganda), f'{sumber}: wav di tar {len(uk)} vs manifest {len(man)} (ganda {ganda}), tak-ada-di-tar {n_tak_ada} — tar terpotong?'
    print(f'{sumber} ← {manifest_src}: {n} baris (manifest {len(man)}, wav di tar {len(uk)}, id ganda dilewati {ganda}, tak-ada-di-tar {n_tak_ada})', flush=True); return n
n_s2 = tambah(*a.sin2.split('=', 1), 'sintetis2') if a.sin2 else 0
n_s3 = sum(tambah(*s.split('=', 1), a.sumber_sin3) for s in a.sin3)
assert rows, 'paket kosong'
bad = [r['id'] for r in rows if not (set(r) == KUNCI and isinstance(r['duration'], int) and 500 <= r['duration'] <= 30000
                                     and '<asr_text>' in r['text'] and r['audio'].startswith(f'{D}/wav/{a.nama}/'))]
assert not bad, ('baris cacat', bad[:5])
ids = [r['id'] for r in rows]; assert len(ids) == len(set(ids)), 'id ganda'
with open(a.keluar, 'w', encoding='utf-8') as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
jam = sum(r['duration'] for r in rows if r['sumber'] != 'tts_jateng') / 3.6e6
print(f'{a.nama}: {len(rows)} baris = tts_jateng {n_jt} + sintetis2 {n_s2} + {a.sumber_sin3} {n_s3}; sintetis {jam:.1f} jam; dibuang {len(buang)}: {buang[:6]}; dikecualikan (prefix) {n_kecuali}')
if a.unggah:
    os.makedirs(f'{B2}/raw', exist_ok=True); shutil.copyfile(a.keluar, f'{B2}/raw/{a.nama}_train.jsonl')
    print('terunggah', f'{B2}/raw/{a.nama}_train.jsonl')
