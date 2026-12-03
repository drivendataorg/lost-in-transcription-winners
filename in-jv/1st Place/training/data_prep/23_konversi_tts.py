#!/usr/bin/env python3
"""konversi_tts.py — webm TTS Jateng → wav 16k mono + manifest baris skema d1_prep.
Verifikasi UTUH: tiap wav dibuka soundfile, durasi 0,5–30 dtk. Tag 50/50 Indonesian/None (konvensi Jember). Path audio = path di VM ($LIT_DATA/wav/tts_jateng/)."""
import json, os, re, subprocess, random, sys
from concurrent.futures import ProcessPoolExecutor
import soundfile as sf
HERE = os.path.dirname(os.path.abspath(__file__))
# audio paths point into the jobs' working folder $LIT_DATA (was the data disk of the original VMs)
D = (os.environ.get('LIT_DATA') or sys.exit('LIT_DATA is not set: export the working folder the training jobs will use')).rstrip('/')
OUT = os.path.join(HERE, 'wav_tts_jateng')
os.makedirs(OUT, exist_ok=True)   # release copy: create the output folder (the original run had it already)
rows = [json.loads(l) for l in open(os.path.join(HERE, 'central_javanese_manifest.jsonl'), encoding='utf-8')]
def bikin_id(p):
    rel = os.path.relpath(p, os.path.join(HERE, 'central_javanese_tts'))
    return 'ttsjt_' + re.sub(r'[^A-Za-z0-9]+', '_', rel[:-5])[:80]
def kerja(r):
    aid = bikin_id(r['audio']); dst = os.path.join(OUT, aid + '.wav')
    if not os.path.exists(dst):
        rc = subprocess.run(['ffmpeg', '-nostdin', '-y', '-i', r['audio'], '-ac', '1', '-ar', '16000', '-f', 'wav', dst],
                            capture_output=True).returncode
        if rc != 0: return (aid, None, 'ffmpeg')
    try:
        info = sf.info(dst); ms = int(info.frames / info.samplerate * 1000)
        if info.samplerate != 16000: return (aid, None, 'sr')
    except Exception: return (aid, None, 'buka')
    return (aid, ms, r['teks'])
with ProcessPoolExecutor(4) as ex:
    hasil = list(ex.map(kerja, rows, chunksize=32))
gagal = [h for h in hasil if h[1] is None]
rng = random.Random(20260831)
n_ok = 0; n_dur = 0
with open(os.path.join(HERE, 'tts_jateng_train.jsonl'), 'w', encoding='utf-8') as f:
    for aid, ms, teks in hasil:
        if ms is None: continue
        if not (500 <= ms <= 30000): n_dur += 1; continue
        tag = 'Indonesian' if rng.random() < 0.5 else 'None'
        f.write(json.dumps({'id': aid, 'sumber': 'tts_jateng', 'audio': f'{D}/wav/tts_jateng/{aid}.wav',
            'audio_aug': None, 'text': f'language {tag}<asr_text>{teks.strip()}', 'prompt': '',
            'duration': ms, 'ref': teks.strip(), 'tag': tag, 'convo': None, 'speaker': None}, ensure_ascii=False) + '\n')
        n_ok += 1
tot_jam = sum(h[1] for h in hasil if h[1]) / 3.6e6
print(f'ok {n_ok} | gagal {len(gagal)} {[g[2] for g in gagal[:5]]} | tersaring-durasi {n_dur} | total {tot_jam:.2f} jam')
