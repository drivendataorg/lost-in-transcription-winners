#!/usr/bin/env python3
"""143_whisper_paket.py — dump anggota Whisper PERSIS tahap C paket Q (main_kolam3w.py tahap_whisper @ f9ad3032) pada klip dev → {id, u:[teks per unit]} utk evaluator 128.
(2 Okt 2026 00:0x WIB; tuas WL = Whisper large-v3 LoRA-FT resep es di data jv, pra-registrasi RENCANA-V2.) Disalin dari paket, BUKAN ditulis ulang:
  wav = librosa.load(mp3, sr=16000, mono) → sf.write float32 (baris 86–89) · unit = lib_segmen.segmen(y, 16000, maks=28) (segmen_klip, baris 92–95) ·
  faster-whisper WhisperModel(compute float16, num_workers 4) · transcribe(language='id', beam_size=1, best_of=1, temperature=0.0, vad_filter=False,
  condition_on_previous_text=False, initial_prompt=WH_PROMPT paket) · segmen → unit lewat titik tengah stempel waktu vs batas kumulatif unit (baris 241–249).
Pembanding sehat: model ZS (Systran faster-whisper-large-v3) lewat skrip INI harus ≈ wasit/a7/wzs_u.jsonl (dump k1 image juri).
RESUME: parts_<nama>.jsonl per klip (flush+fsync). Pakai: 143_whisper_paket.py --clips DIR_MP3 --ids ids.txt --model DIR_CT2 --wav DIR --out DIR --lib DIR --nama X [--limit n]"""
import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
ap = argparse.ArgumentParser()
for k in ('clips', 'ids', 'model', 'wav', 'out', 'lib', 'nama'): ap.add_argument(f'--{k}', required=True)
ap.add_argument('--limit', type=int, default=0); ap.add_argument('--workers', type=int, default=4)
ap.add_argument('--device', default='cuda'); ap.add_argument('--compute', default='float16')   # cpu/int8 HANYA utk uji lokal VPS
ap.add_argument('--lang', default='id', help='2 Okt WT: token bahasa dekode (paket: id)')
ap.add_argument('--tanpa-prompt', action='store_true', help='2 Okt 11:5x (tuas NP): initial_prompt=None utk Whisper-2 (dilatih tanpa prompt)')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); os.makedirs(a.wav, exist_ok=True)
sys.path.insert(0, a.lib); from lib_segmen import segmen as potong
import numpy as np, soundfile as sf, librosa
WH_LANG, WH_BEAM, SEGMEN = a.lang, 1, 28.0
WH_PROMPT = "Eh iya, jadi aku tuh kemarin pas pulang sekolah, terus ya gitu. Lha kowe piye? Iso ora? Nggak apa-apa, santai wae."   # = main_kolam3w.py baris 42 (bawaan LIT_WH_PROMPT)
if a.tanpa_prompt: WH_PROMPT = None
def log(*x): print(f'[{time.strftime("%H:%M:%S")}]', *x, flush=True)
ids = [l.strip() for l in open(a.ids) if l.strip()][: a.limit or None]
def wav(i):   # main_kolam3w baris 86–89
    p = os.path.join(a.wav, i + '.mp3.wav')
    if not os.path.exists(p):
        y, _ = librosa.load(os.path.join(a.clips, i + '.mp3'), sr=16000, mono=True); sf.write(p + '.tmp.wav', y.astype(np.float32), 16000); os.replace(p + '.tmp.wav', p)
    return p
def segmen_klip(p):   # baris 92–95
    y, sr = sf.read(p, dtype='float32'); assert sr == 16000, p
    if y.ndim > 1: y = y.mean(axis=1)
    return potong(y, sr, maks=SEGMEN)
PARTS = os.path.join(a.out, f'parts_{a.nama}.jsonl'); G = {}
if os.path.exists(PARTS):
    for l in open(PARTS, encoding='utf-8'):
        try: d = json.loads(l); G[d['id']] = d['u']
        except json.JSONDecodeError: pass
from faster_whisper import WhisperModel
t0 = time.time(); m = WhisperModel(a.model, device=a.device, compute_type=a.compute, num_workers=a.workers); log(f'model {a.model} dimuat ({time.time()-t0:.0f}s) · klip {len(ids)} · sudah {len(G)}')
def satu(i):
    p = wav(i); segs_audio = segmen_klip(p); batas = []; acc = 0.0
    for y in segs_audio: acc += len(y) / 16000.0; batas.append(acc)
    teks = [[] for _ in segs_audio]
    segs, _ = m.transcribe(p, language=WH_LANG, beam_size=WH_BEAM, best_of=WH_BEAM, temperature=0.0, vad_filter=False, condition_on_previous_text=False, initial_prompt=WH_PROMPT)
    for sg in segs:
        mid = 0.5 * (sg.start + sg.end); ui = next((k for k, b in enumerate(batas) if mid < b), len(batas) - 1)
        t_ = sg.text.strip()
        if t_: teks[ui].append(t_)
    return i, [' '.join(t) for t in teks]
todo = [i for i in ids if i not in G]; fp = open(PARTS, 'a', encoding='utf-8'); t1 = time.time(); n = 0
with ThreadPoolExecutor(max_workers=a.workers) as ex:
    for i, u in ex.map(satu, todo):
        G[i] = u; fp.write(json.dumps({'id': i, 'u': u}, ensure_ascii=False) + '\n'); fp.flush(); os.fsync(fp.fileno()); n += 1
        if n % 50 == 0: log(f'DENYUT {a.nama} {n}/{len(todo)} klip ({(time.time()-t1)/n:.2f} dtk/klip)')
fp.close()
with open(os.path.join(a.out, f'{a.nama}.jsonl'), 'w', encoding='utf-8') as fo:
    for i in ids: fo.write(json.dumps({'id': i, 'u': G[i]}, ensure_ascii=False) + '\n')
nu = sum(len(G[i]) for i in ids); kosong = sum(1 for i in ids if not any(x.strip() for x in G[i]))
log(f'SELESAI nama={a.nama} klip={len(ids)} unit={nu} klip-kosong={kosong} detik={time.time()-t1:.0f} contoh={G[ids[0]][0][:80]!r}')
