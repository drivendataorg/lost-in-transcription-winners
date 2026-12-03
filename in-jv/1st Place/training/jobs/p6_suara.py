#!/usr/bin/env python3
"""Pabrik suara v2 (run-5 → sintetis3). Resep = pabrik_suara_v1 yang disetujui user (VoxCPM2 + LoRA g1 step_0002000,
persona tekstual, tanpa leksikon, aug 3-mode bersih/opus/tempo, wav 16k mono) dengan perubahan:
  - PERSONA_N persona per teks (default 4; keragaman teks > keragaman suara utk teks yang sama),
  - shard SHARD/NSHARD atas daftar teks (paralel lintas GPU; tiap shard volume & instance sendiri),
  - teks dibersihkan dari tanda markdown (*kata*, _kata_) yang muncul di keluaran Gemma run-5,
  - resume: klip yang sudah ada dilewati (skip-done); DENYUT tiap 25 klip + laju klip/mnt.
Pakai: p6_suara.py --base DIR --lora DIR --teks kandidat.jsonl --keluar DIR --shard I --nshard N [--persona-n 4] [--limit K]"""
import argparse, json, os, random, re, subprocess, time, signal

ap = argparse.ArgumentParser()
ap.add_argument('--base', required=True); ap.add_argument('--lora', required=True)
ap.add_argument('--teks', required=True); ap.add_argument('--keluar', required=True)
ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshard', type=int, default=1)
ap.add_argument('--persona-n', type=int, default=4); ap.add_argument('--limit', type=int, default=0)
# 6 Sep (v6 U0-A): --tempo = pengali tempo dasar semua klip (1,15 ≈ penutur 1 dev, 1,96 kata/dtk); id 's0_*' (sidang telinga) tak dipercepat.
# --nama = nama paket keluaran (sintetis4 utk v6) → prefix id klip, path audio, tag.
ap.add_argument('--tempo', type=float, default=1.0); ap.add_argument('--nama', default='sintetis3')
# 6 Sep (usul efisiensi user "satu GPU kerja paralel"): --sub/--nsub = sub-shard DALAM satu instance → NSUB proses berbagi 1 GPU
# (VoxCPM2 kecil, generate 1 klip/proses = GPU tak jenuh). Tiap proses manifest sendiri (manifest_sub<j>.jsonl; append bersama dari
# beberapa proses bisa memotong baris), wav ke dir yang sama (id unik per teks×persona). Default nsub=1 = perilaku lama persis.
ap.add_argument('--sub', type=int, default=0); ap.add_argument('--nsub', type=int, default=1)
# 6 Sep 23:00 (vonis telinga user S2: mutu bergantung persona; mas-warung & mbak-curhat 'seperti orang baca'): --persona-set = indeks persona yang dipakai (mis. 0,1,2,3)
ap.add_argument('--persona-set', default='', help='indeks persona dipisah koma; kosong = semua 6')
# 7 Sep 08:10: --persona-file = JSON {persona:[{id,teks}]} (v2/pabrik/persona_v7.json) menggantikan 6 persona bawaan; indeks = urutan berkas
ap.add_argument('--persona-file', default='', help='JSON daftar persona (menggantikan PERSONA bawaan)')
a = ap.parse_args()
PREFIX = {'sintetis3': 's3', 'sintetis4': 's4', 'sintetis5': 's5'}.get(a.nama, a.nama[:3])
os.makedirs(a.keluar + '/wav', exist_ok=True)
rng = random.Random(20260906 + a.shard + 1000 * a.sub)
SR = 48000
PERSONA = ["(cowok muda santai ngobrol, logat Jawa medhok)", "(ibu-ibu ramah cerita santai, logat Jawa)",
           "(bapak-bapak kalem ngobrol pelan, logat Jawa medhok)", "(cewek muda semangat cerita ke temen, logat Jawa)",
           "(mas-mas warung ngobrol santai banget, medhok)", "(mbak-mbak muda curhat santai, logat Jawa)"]
if a.persona_file: PERSONA = [q['teks'] for q in json.load(open(a.persona_file, encoding='utf-8'))['persona']]
PSET = [int(x) for x in a.persona_set.split(',') if x.strip() != ''] or list(range(len(PERSONA)))   # indeks asli tetap dicatat di manifest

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
rows = [r for i, r in enumerate(rows) if i % a.nsub == a.sub]   # sub-shard (setelah limit → uji kecil tetap terbagi rata antar proses)
SUB = f'sub{a.sub}/{a.nsub} ' if a.nsub > 1 else ''
print(f'teks total {len(semua)}, shard {a.shard}/{a.nshard} {SUB}→ {len(rows)} teks × {a.persona_n} persona', flush=True)

from voxcpm import VoxCPM
import soundfile as sf
# 6 Sep S2: --lora none = VoxCPM2 dasar TANPA LoRA-jv (DOKCEK core.py: lora_weights_path: Optional[str] = None → bobot dasar saja)
m = VoxCPM.from_pretrained(a.base, load_denoiser=False, lora_weights_path=(None if a.lora.lower() == 'none' else a.lora))
man = open(a.keluar + ('/manifest.jsonl' if a.nsub == 1 else f'/manifest_sub{a.sub}.jsonl'), 'a', encoding='utf-8')
n_baru = 0; n_lewat = 0; n_hang = 0; total = len(rows) * a.persona_n; t0 = time.time()
# 7 Sep 03:05 INSIDEN: proses sub0 (NPROC=3) MACET 3 jam di klip ke-301 tanpa error/traceback (RUNID 2300s5) → WATCHDOG per klip:
# generate dibatasi HANG_DETIK (default 300); lewat batas → klip DILEWATI + dicatat (LEWAT-HANG), bukan menggantung selamanya. ffmpeg timeout 120 dtk.
HANG_DETIK = int(os.environ.get('HANG_DETIK', '300'))
class Macet(Exception): pass
def _alarm(sig, frm): raise Macet()
signal.signal(signal.SIGALRM, _alarm)
for i, r in enumerate(rows):
    teks = bersih(r['teks'])
    for p in range(a.persona_n):
        pid = PSET[(i + p) % len(PSET)]               # persona berputar dalam PSET (indeks asli 0-5 dicatat)
        cid = f"{PREFIX}_{r['id']}_p{pid}"
        fin = f"{a.keluar}/wav/{cid}.wav"
        if os.path.isfile(fin) and os.path.getsize(fin) > 1000: n_lewat += 1; continue   # resume / skip-done
        signal.alarm(HANG_DETIK)
        try: wav = m.generate(text=PERSONA[pid] + ' ' + kaya(teks))
        except Macet:
            n_hang += 1; print(f'LEWAT-HANG {cid} (>{HANG_DETIK} dtk): {teks[:80]!r}', flush=True); continue
        finally: signal.alarm(0)
        mentah = f'/tmp/mentah_{os.getpid()}.wav'
        sf.write(mentah, wav, SR)
        mode = (i + p) % 3
        t_base = 1.0 if str(r['id']).startswith('s0_') else a.tempo
        if mode == 2: af = ['-af', f'atempo={rng.uniform(0.94, 1.08) * t_base:.3f},volume={rng.uniform(0.6, 1.3):.2f}']
        elif abs(t_base - 1.0) > 1e-6: af = ['-af', f'atempo={t_base:.3f}']
        else: af = []
        # 7 Sep 03:45 INSIDEN ke-2: ffmpeg konversi akhir >120 dtk (TimeoutExpired) → job FAIL full-rc. Kini: ffmpeg macet = LEWAT-HANG (klip dilewati,
        # dicatat dgn durasi mentah), bukan menjatuhkan seluruh job; berkas keluaran setengah jadi dihapus agar resume tidak memungutnya.
        try:
            if mode == 1:
                br = rng.choice(['16k', '20k', '24k'])
                subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', mentah, '-c:a', 'libopus', '-b:a', br, f'/tmp/o_{os.getpid()}.ogg'], check=True, timeout=120)
                subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', f'/tmp/o_{os.getpid()}.ogg', mentah], check=True, timeout=120)
            subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', mentah, '-ac', '1', '-ar', '16000', '-sample_fmt', 's16'] + af + [fin], check=True, timeout=120)
        except subprocess.TimeoutExpired:
            n_hang += 1; dur = (os.path.getsize(mentah) - 44) / (SR * 4) if os.path.exists(mentah) else -1
            print(f'LEWAT-HANG ffmpeg {cid} (mentah {dur:.0f} dtk): {teks[:80]!r}', flush=True)
            for f_ in (fin, f'/tmp/o_{os.getpid()}.ogg'):
                if os.path.exists(f_): os.remove(f_)
            continue
        man.write(json.dumps({'id': cid, 'audio': f'{a.nama}/{cid}.wav', 'text_raw': r['teks'], 'text': teks,
                              'tag': a.nama, 'kelas': r.get('kelas'), 'persona': pid, 'tempo': t_base,
                              'aug': ['bersih', 'opus', 'tempo'][mode], 'sumber_teks': r['id']}, ensure_ascii=False) + '\n')
        n_baru += 1
        if n_baru % 25 == 0:
            man.flush(); laju = n_baru / max((time.time() - t0) / 60, 1e-6)
            print(f'DENYUT suara {SUB}{n_baru} baru + {n_lewat} lewat / target {total} laju={laju:.1f} klip/mnt', flush=True)
man.close()
print(f'SUARA-SELESAI {SUB}baru={n_baru} lewat={n_lewat} hang={n_hang} target={total} menit={(time.time()-t0)/60:.1f}', flush=True)
