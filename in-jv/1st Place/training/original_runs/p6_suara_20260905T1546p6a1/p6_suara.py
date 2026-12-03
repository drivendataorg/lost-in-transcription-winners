#!/usr/bin/env python3
"""Pabrik suara v2 (run-5 → sintetis3). Resep = pabrik_suara_v1 yang disetujui user (VoxCPM2 + LoRA g1 step_0002000,
persona tekstual, tanpa leksikon, aug 3-mode bersih/opus/tempo, wav 16k mono) dengan perubahan:
  - PERSONA_N persona per teks (default 4; keragaman teks > keragaman suara utk teks yang sama),
  - shard SHARD/NSHARD atas daftar teks (paralel lintas GPU; tiap shard volume & instance sendiri),
  - teks dibersihkan dari tanda markdown (*kata*, _kata_) yang muncul di keluaran Gemma run-5,
  - resume: klip yang sudah ada dilewati (skip-done); DENYUT tiap 25 klip + laju klip/mnt.
Pakai: p6_suara.py --base DIR --lora DIR --teks kandidat.jsonl --keluar DIR --shard I --nshard N [--persona-n 4] [--limit K]"""
import argparse, json, os, random, re, subprocess, time

ap = argparse.ArgumentParser()
ap.add_argument('--base', required=True); ap.add_argument('--lora', required=True)
ap.add_argument('--teks', required=True); ap.add_argument('--keluar', required=True)
ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshard', type=int, default=1)
ap.add_argument('--persona-n', type=int, default=4); ap.add_argument('--limit', type=int, default=0)
a = ap.parse_args()
os.makedirs(a.keluar + '/wav', exist_ok=True)
rng = random.Random(20260906 + a.shard)
SR = 48000
PERSONA = ["(cowok muda santai ngobrol, logat Jawa medhok)", "(ibu-ibu ramah cerita santai, logat Jawa)",
           "(bapak-bapak kalem ngobrol pelan, logat Jawa medhok)", "(cewek muda semangat cerita ke temen, logat Jawa)",
           "(mas-mas warung ngobrol santai banget, medhok)", "(mbak-mbak muda curhat santai, logat Jawa)"]

def bersih(t):
    t = re.sub(r'[*_`]+', '', t)                 # markdown Gemma
    t = re.sub(r'\s+', ' ', t).strip()
    return t
def kaya(t):   # pungtuasi prosodi (resep v1)
    t = re.sub(r'\b(tapi|terus|soale|karena|padahal|makanya|pokoke|jadine|lah)\b', r', \1', t)
    t = re.sub(r'\s+,', ',', t); t = re.sub(r',{2,}', ',', t)
    return t

semua = [json.loads(l) for l in open(a.teks, encoding='utf-8') if l.strip()]
rows = [r for i, r in enumerate(semua) if i % a.nshard == a.shard]
if a.limit: rows = rows[: a.limit]
print(f'teks total {len(semua)}, shard {a.shard}/{a.nshard} → {len(rows)} teks × {a.persona_n} persona', flush=True)

from voxcpm import VoxCPM
import soundfile as sf
m = VoxCPM.from_pretrained(a.base, load_denoiser=False, lora_weights_path=a.lora)
man = open(a.keluar + '/manifest.jsonl', 'a', encoding='utf-8')
n_baru = 0; n_lewat = 0; total = len(rows) * a.persona_n; t0 = time.time()
for i, r in enumerate(rows):
    teks = bersih(r['teks'])
    for p in range(a.persona_n):
        pid = (i + p) % len(PERSONA)                  # persona berputar agar tiap teks dapat 4 suara berbeda
        cid = f"s3_{r['id']}_p{pid}"
        fin = f"{a.keluar}/wav/{cid}.wav"
        if os.path.isfile(fin) and os.path.getsize(fin) > 1000: n_lewat += 1; continue   # resume / skip-done
        wav = m.generate(text=PERSONA[pid] + ' ' + kaya(teks))
        mentah = f'/tmp/mentah_{os.getpid()}.wav'
        sf.write(mentah, wav, SR)
        mode = (i + p) % 3
        if mode == 1:
            br = rng.choice(['16k', '20k', '24k'])
            subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', mentah, '-c:a', 'libopus', '-b:a', br, f'/tmp/o_{os.getpid()}.ogg'], check=True)
            subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', f'/tmp/o_{os.getpid()}.ogg', mentah], check=True)
        af = ['-af', f'atempo={rng.uniform(0.94, 1.08):.3f},volume={rng.uniform(0.6, 1.3):.2f}'] if mode == 2 else []
        subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', mentah, '-ac', '1', '-ar', '16000', '-sample_fmt', 's16'] + af + [fin], check=True)
        man.write(json.dumps({'id': cid, 'audio': f'sintetis3/{cid}.wav', 'text_raw': r['teks'], 'text': teks,
                              'tag': 'sintetis3', 'kelas': r.get('kelas'), 'persona': pid,
                              'aug': ['bersih', 'opus', 'tempo'][mode], 'sumber_teks': r['id']}, ensure_ascii=False) + '\n')
        n_baru += 1
        if n_baru % 25 == 0:
            man.flush(); laju = n_baru / max((time.time() - t0) / 60, 1e-6)
            print(f'DENYUT suara {n_baru} baru + {n_lewat} lewat / target {total} laju={laju:.1f} klip/mnt', flush=True)
man.close()
print(f'SUARA-SELESAI baru={n_baru} lewat={n_lewat} target={total} menit={(time.time()-t0)/60:.1f}', flush=True)
