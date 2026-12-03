"""Build latih_ref.tsv / val_ref.tsv (clip name <session>_<start5>_<end5>.wav + transcript) from the MDC download of the
Jember Javanese Spontaneous Speech Corpus (TSV columns: Audio file name, start, end, text). Validation sessions: split_val_sesi.txt.
Usage: jember_ref.py <corpus.tsv> <split_val_sesi.txt> <out_dir>"""
import csv, os, sys
tsv, split, out = sys.argv[1], sys.argv[2], sys.argv[3]
val = {l.strip() for l in open(split, encoding='utf-8') if l.strip()}
def det(t):
    h, m, s = t.strip().split(':'); return int(h) * 3600 + int(m) * 60 + int(float(s))
os.makedirs(out, exist_ok=True)
fl, fv = open(f'{out}/latih_ref.tsv', 'w', encoding='utf-8'), open(f'{out}/val_ref.tsv', 'w', encoding='utf-8')
for r in csv.DictReader(open(tsv, encoding='utf-8'), delimiter='\t'):
    sesi = r['Audio file name'].strip()
    a, b = det(r['start']), det(r['end'])
    nama = f"{sesi}_{a:05d}_{max(b, a + 1):05d}.wav"   # zero-length rows (end == start) get one second
    (fv if sesi in val else fl).write(f"{nama}\t{r['text']}\n")
