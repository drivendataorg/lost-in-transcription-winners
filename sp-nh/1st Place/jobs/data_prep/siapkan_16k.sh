#!/bin/bash
# resample 48k->16k mono + ref tsv per split resmi; nice-19 agar tak ganggu sesi lain
cd "${LIT_DATA:?set LIT_DATA (README)}/lomba-transkripsi/nahuatl/tetelancingo_nahuatl" || exit 1   # corpus folder (README, Training data preparation)
mkdir -p klip16k
python3 - <<'PY'
import csv, os, subprocess
r = list(csv.DictReader(open('corpus.tsv', encoding='utf-8'), delimiter='\t'))
refs = {'train': open('ref_train.tsv','w',encoding='utf-8'), 'test': open('ref_test.tsv','w',encoding='utf-8')}
n = 0
for x in r:
    src = f"audios/{x['audio_file']}"; dst = f"klip16k/{x['audio_file']}"
    if not os.path.exists(dst):
        subprocess.run(['nice','-n','19','ffmpeg','-v','quiet','-i',src,'-ar','16000','-ac','1',dst], check=True)
    refs[x['split']].write(f"{x['audio_file']}\t{x['sentence']}\n"); n += 1
    if n % 400 == 0: print(n, flush=True)
print('SIAP-16K', n)
PY
