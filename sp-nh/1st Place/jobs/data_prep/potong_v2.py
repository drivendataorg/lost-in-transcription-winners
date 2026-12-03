"""Potong SLR92: eaf (parse_eaf) + wav sesi -> klip 16k /data/klip_slr92 +
ref_slr92.tsv. Saring 2-30 dtk & >=2 kata. Wav sesi diresample dulu via ffmpeg.
Pakai: potong_slr92.py <dir_eaf> <dir_wav> <dir_out>"""
import glob
import os
import re
import subprocess
import sys

import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parse_eaf import parse_satu

dir_eaf, dir_wav, dir_out = sys.argv[1:4]
os.makedirs(f'{dir_out}/klip_slr92', exist_ok=True)
wav_map = {}
for w in glob.glob(f'{dir_wav}/**/*.wav', recursive=True):
    wav_map[os.path.basename(w)] = w

eafs = sorted(glob.glob(f'{dir_eaf}/**/*.eaf', recursive=True))
tot = 0
ms_tot = 0
hilang = 0
with open(f'{dir_out}/ref_slr92.tsv', 'w', encoding='utf-8') as o:
    for i, f in enumerate(eafs):
        b = re.split(r'_ed-\d{4}', os.path.basename(f)[:-4])[0]
        wav = wav_map.get(b + '.wav')
        if not wav:
            hilang += 1
            continue
        tmp = f"{dir_out}/sesi16k_tmp.wav"
        subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i',
                        wav, '-ac', '1', '-ar', '16000', tmp], check=True)
        audio, sr = sf.read(tmp, dtype='int16')
        for tid, a, bms, t in parse_satu(f, True):
            dur = bms - a
            if dur < 2000 or dur > 30000 or len(t.split()) < 2:
                continue
            seg = audio[a * 16:bms * 16]
            if len(seg) < 32000:
                continue
            nama = f'slr_{i:04d}_{a:09d}.wav'
            sf.write(f'{dir_out}/klip_slr92/{nama}', seg, 16000)
            o.write(f'{nama}\t{t}\n')
            tot += 1
            ms_tot += dur
        if i % 25 == 0:
            print(f'{i}/{len(eafs)} eaf | {tot} klip', flush=True)
print(f'POTONG-SLR92-SELESAI {tot} klip | {ms_tot/3600000:.1f} jam | wav hilang {hilang}', flush=True)
