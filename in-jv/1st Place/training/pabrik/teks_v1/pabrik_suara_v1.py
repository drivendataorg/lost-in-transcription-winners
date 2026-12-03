#!/usr/bin/env python3
"""Pabrik suara v1: 277 teks Gemma × 6 persona (resep pemenang sidang: persona tekstual + pungtuasi,
TANPA leksikon [belum diaudit user] & TANPA kloning). Keluaran: wav 16k mono siap-ASR + manifest.
Aug 3-mode per (teks,persona): bersih / opus / tempo±gain. Resume: klip ada dilewati. DENYUT tiap 50."""
import argparse, json, os, random, re, subprocess

ap = argparse.ArgumentParser()
ap.add_argument('--base', required=True)
ap.add_argument('--lora', required=True)
ap.add_argument('--teks', required=True)
ap.add_argument('--keluar', required=True)
ap.add_argument('--limit', type=int, default=0)
a = ap.parse_args()
os.makedirs(a.keluar + '/wav', exist_ok=True)
rng = random.Random(20260905)
SR = 48000
PERSONA = ["(cowok muda santai ngobrol, logat Jawa medhok)", "(ibu-ibu ramah cerita santai, logat Jawa)",
           "(bapak-bapak kalem ngobrol pelan, logat Jawa medhok)", "(cewek muda semangat cerita ke temen, logat Jawa)",
           "(mas-mas warung ngobrol santai banget, medhok)", "(mbak-mbak muda curhat santai, logat Jawa)"]
def kaya(t):
    t = re.sub(r'\b(tapi|terus|soale|karena|padahal|makanya|pokoke|jadine|lah)\b', r', \1', t)
    t = re.sub(r'\s+,', ',', t); t = re.sub(r',{2,}', ',', t)
    return t
rows = [json.loads(l) for l in open(a.teks, encoding='utf-8')]
if a.limit: rows = rows[: a.limit]

from voxcpm import VoxCPM
import soundfile as sf
m = VoxCPM.from_pretrained(a.base, load_denoiser=False, lora_weights_path=a.lora)
man = open(a.keluar + '/manifest.jsonl', 'a', encoding='utf-8')
n_baru = 0; total = len(rows) * len(PERSONA)
for i, r in enumerate(rows):
    for p in range(len(PERSONA)):
        cid = f"{r['id']}_p{p}"
        fin = f"{a.keluar}/wav/{cid}.wav"
        if os.path.isfile(fin) and os.path.getsize(fin) > 1000: continue
        wav = m.generate(text=PERSONA[p] + ' ' + kaya(r['teks_tts']))
        mentah = f'/tmp/mentah_{os.getpid()}.wav'
        sf.write(mentah, wav, SR)
        mode = (i + p) % 3
        if mode == 1:
            br = rng.choice(['16k', '20k', '24k'])
            subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', mentah, '-c:a', 'libopus', '-b:a', br, '/tmp/o.ogg'], check=True)
            subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', '/tmp/o.ogg', mentah], check=True)
        af = ['-af', f'atempo={rng.uniform(0.94, 1.08):.3f},volume={rng.uniform(0.6, 1.3):.2f}'] if mode == 2 else []
        subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', mentah, '-ac', '1', '-ar', '16000', '-sample_fmt', 's16'] + af + [fin], check=True)
        man.write(json.dumps({'id': cid, 'audio': f'sintetis2/{cid}.wav', 'text_raw': r['teks_tts'],
                              'text': r['label'], 'tag': 'sintetis2', 'kelas': r.get('kelas'),
                              'persona': p, 'aug': ['bersih', 'opus', 'tempo'][mode]}, ensure_ascii=False) + '\n')
        n_baru += 1
        if n_baru % 50 == 0:
            man.flush(); print(f'DENYUT suara {n_baru} baru / target {total}', flush=True)
man.close()
print(f'SUARA-SELESAI baru={n_baru} target={total}', flush=True)
