#!/usr/bin/env python3
"""Build `sft_es/` (the competition dev set in the format used by the training jobs) from the official dev-set download.

Input : the extracted competition dev set (`enspa_dev/` with `metadata.tsv` and `clips/*.mp3`).
Output: <out>/sft_es/
  wav/<id>.wav            16 kHz mono 16-bit PCM, made with `ffmpeg -i <id>.mp3 -ar 16000 -ac 1 <id>.wav`
  train_full.jsonl        all 155 clips (used by r3ft_es to train the shipped r3ft model)
  train_A.jsonl / eval_A.tsv   speaker fold A: train on speaker 1, evaluate on speaker 2 (weight selection only)
  train_B.jsonl / eval_B.tsv   speaker fold B: train on speaker 2, evaluate on speaker 1 (weight selection only)
Rows keep the order of metadata.tsv. Manifest row: {"audio": "$LIT_DATA/sft_es/wav/<id>.wav" (the original runs used `/data`),
"text": "language English<asr_text>" + transcript, "prompt": "", "ref": transcript, "tag": "dev", "duration": seconds (2 decimals)}.

Checked on 7 Oct 2026 against the archived `sft_es.tar` used by all runs (sha256 fec026a7e0ef2745…): 155/155 wav files are byte-identical
(ffmpeg 4.4.2), and the manifests and eval tables are identical except that 25 of the 155 `duration` values differ by at most 0.01 s.
The trainer only uses int(duration) (length grouping), which is the same for all 155 clips, so the training input is unchanged.
The archived tar also held `train_*_replay.jsonl` (300 Bangor validation clips); no stage of the v15 chain uses them.

Usage: python training/data_prep/bangun_sft_es.py <enspa_dev/> <out_dir>     (then: tar cf sft_es.tar -C <out_dir> sft_es)
"""
import csv, json, os, subprocess, sys, wave

if not os.environ.get('LIT_DATA'):   # release: manifests point to $LIT_DATA/sft_es/wav, where the jobs unpack sft_es.tar (was `/data`)
    sys.exit('bangun_sft_es.py: set LIT_DATA to the working folder the training jobs use (see training/jobs/lit_env.sh)')
LIT_DATA = os.path.abspath(os.environ['LIT_DATA'])

src, out = sys.argv[1], os.path.join(sys.argv[2], 'sft_es')
os.makedirs(os.path.join(out, 'wav'), exist_ok=True)
rows = list(csv.DictReader(open(os.path.join(src, 'metadata.tsv'), encoding='utf-8'), delimiter='\t'))
assert len(rows) == 155 and {r['speaker'] for r in rows} == {'1', '2'}, 'unexpected dev metadata'
man = []
for r in rows:
    cid = r['audio_filename'].rsplit('.', 1)[0]
    wav = os.path.join(out, 'wav', cid + '.wav')
    if not os.path.exists(wav):
        subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', os.path.join(src, 'clips', r['audio_filename']),
                        '-ar', '16000', '-ac', '1', wav], check=True)
    with wave.open(wav) as w:
        dur = round(w.getnframes() / w.getframerate(), 2)
    man.append((r['speaker'], cid, {'audio': f'{LIT_DATA}/sft_es/wav/{cid}.wav', 'text': 'language English<asr_text>' + r['transcript'],
                                    'prompt': '', 'ref': r['transcript'], 'tag': 'dev', 'duration': dur}))

def tulis(nama, isi):
    with open(os.path.join(out, nama), 'w', encoding='utf-8') as f:
        f.writelines(isi)

tulis('train_full.jsonl', [json.dumps(m, ensure_ascii=False) + '\n' for _, _, m in man])
for fold, latih, uji in (('A', '1', '2'), ('B', '2', '1')):
    tulis(f'train_{fold}.jsonl', [json.dumps(m, ensure_ascii=False) + '\n' for s, _, m in man if s == latih])
    tulis(f'eval_{fold}.tsv', [f"{c}.wav\t{m['ref']}\n" for s, c, m in man if s == uji])
print(f'{len(man)} clips -> {out}')
