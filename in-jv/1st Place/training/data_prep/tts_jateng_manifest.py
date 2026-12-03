"""Build central_javanese_manifest.jsonl (input of 23_konversi_tts.py) from the MDC download of "TTS Central Javanese" (cml5bn4k900aame07u0rwidcg).
Unpack the download so that <dir>/isi/RECORDING TTS/recordings (N)/ holds the webm files and mapping.tsv (audio_filename, sentence).
tts_jateng_urutan.txt fixes the row order we used (file names only); the order matters because 23_konversi_tts.py draws the language tag
of each row from a seeded random generator.
Usage: tts_jateng_manifest.py <dir> tts_jateng_urutan.txt > central_javanese_manifest.jsonl"""
import csv, json, os, sys
root, urutan = sys.argv[1], sys.argv[2]
teks = {}
for d, _, fs in os.walk(os.path.join(root, 'isi')):
    if 'mapping.tsv' in fs:
        for r in csv.DictReader(open(os.path.join(d, 'mapping.tsv'), encoding='utf-8'), delimiter='\t'):
            teks[os.path.relpath(os.path.join(d, r['audio_filename']), os.path.join(root, 'isi'))] = r['sentence']
for rel in (l.rstrip('\n') for l in open(urutan, encoding='utf-8') if l.strip()):
    sys.stdout.write(json.dumps({'audio': f'{os.path.basename(root.rstrip("/"))}/isi/{rel}', 'teks': teks[rel]}, ensure_ascii=False) + '\n')
