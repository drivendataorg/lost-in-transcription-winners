"""Rebuild the packed synthetic training lists from the MDC releases.
Inputs: the extracted MDC dataset "Synthetic Javanese-Indonesian Conversational Speech" (folder with metadata.tsv and audio/) and
raw/tts_jateng_train.jsonl (TTS Central Javanese, written by 23_konversi_tts.py).
Outputs (the files read by the training jobs, see README "Inputs"):
  jatengsin3_train.jsonl = TTS Central Javanese + synthetic batches 2 and 3 (13,624 rows)
  u0b_train.jsonl        = synthetic batch 5 (4,364 rows)
  jatengsin2_train.jsonl = TTS Central Javanese + synthetic batch 2 (6,179 rows; training data of the filter model)
and, with --tar, jatengsin3_wav.tar / u0b_wav.tar / jatengsin2_wav.tar (the wav files of each list; the TTS Central Javanese wavs are taken from --tts-wav).
Usage: sintetis_dari_mdc.py <mdc_folder> <tts_jateng_train.jsonl> <out_dir> [--tar --tts-wav <dir of tts_jateng wavs>]"""
import argparse, csv, json, os, tarfile
ap = argparse.ArgumentParser(); ap.add_argument('mdc'); ap.add_argument('tts'); ap.add_argument('out')
ap.add_argument('--tar', action='store_true'); ap.add_argument('--tts-wav', default='')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
# audio paths in the lists point into the jobs' working folder: $LIT_DATA/wav/<name>/ (was the data disk of the original VMs)
D = (os.environ.get('LIT_DATA') or exit('LIT_DATA is not set: export the working folder the training jobs will use')).rstrip('/')
meta = list(csv.DictReader(open(os.path.join(a.mdc, 'metadata.tsv'), encoding='utf-8'), delimiter='\t'))
def baris(m, nama):
    tag = m['language_tag'] or 'None'; ref = m['transcript']
    return {'id': m['id'], 'sumber': m['subset'], 'audio': f"{D}/wav/{nama}/{m['id']}.wav", 'audio_aug': None,
            'text': f'language {tag}<asr_text>{ref}', 'prompt': '', 'duration': int(round(float(m['duration_s']) * 1000)), 'ref': ref,
            'tag': tag, 'convo': None, 'speaker': None}
tts = [json.loads(l) for l in open(a.tts, encoding='utf-8') if l.strip()]
def tts_di(nama): return [dict(r, audio=r['audio'].replace(f'{D}/wav/tts_jateng/', f'{D}/wav/{nama}/')) for r in tts]
paket = {'jatengsin3': tts_di('jatengsin3') + [baris(m, 'jatengsin3') for m in meta if m['subset'] in ('sintetis2', 'sintetis3')],
         'u0b': [baris(m, 'u0b') for m in meta if m['subset'] == 'sintetis5'],
         'jatengsin2': tts_di('jatengsin2') + [baris(m, 'jatengsin2') for m in meta if m['subset'] == 'sintetis2']}
for nama, rows in paket.items():
    with open(os.path.join(a.out, f'{nama}_train.jsonl'), 'w', encoding='utf-8') as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(nama, len(rows), 'rows')
    if a.tar:
        with tarfile.open(os.path.join(a.out, f'{nama}_wav.tar'), 'w') as t:
            for r in rows:
                b = os.path.basename(r['audio'])
                src = os.path.join(a.tts_wav, b) if r['sumber'] == 'tts_jateng' else os.path.join(a.mdc, 'audio', r['sumber'], b)
                t.add(src, arcname=f'wav_{nama}/{b}')   # the jobs unpack wav_<name>/ (as k2_gabung_extra.sh packs it)
