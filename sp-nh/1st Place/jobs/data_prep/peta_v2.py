"""Bangun peta perbaikan teks SLR92 (v1 → v2) dari berkas ELAN asli, kunci = (teks_v1_lower, audio_size) persis spt parquet ds_campur.
v2: pertahankan penanda kata terpotong 'kata...' (dinilai resmi), buang komentar (…) dan [...] tak terdengar, buang tier Turns (nama penutur = label sampah).
Keluaran: peta_v2.tsv (teks_v1 \t audio_size \t teks_v2 \t tier_turns[0/1])"""
import glob, os, re, sys, unicodedata, collections, xml.etree.ElementTree as ET
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from parse_eaf import bersih as bersih_v1, LEWATI
def bersih_v2(t):
    t = re.sub(r'\{[^}]*\}', ' ', t); t = re.sub(r'\([^)]*\)', ' ', t)   # komentar {..} dan (..)
    t = re.sub(r'\[\.\.\.\]', ' ', t); t = t.replace('[', '').replace(']', '')   # [...] tak terdengar dibuang; [i]ka → ika
    t = t.replace('*', ' ').replace('…', '...')
    t = re.sub(r'(\w)\.{3,}', r'\1...', t); t = re.sub(r'(^|\s)\.{3,}(?=\s|$)', ' ', t)   # '...' menempel ke kata dipertahankan; '...' lepas dibuang
    t = t.replace(':', ''); t = re.sub(r'\s+', ' ', t).strip(' .,;'); return t.strip()
def norm(t): return unicodedata.normalize('NFC', t).lower().strip()
src = sys.argv[1]; out = open(sys.argv[2], 'w', encoding='utf-8'); n = 0; nturn = 0; nel = 0; kunci = collections.Counter()
for f in sorted(glob.glob(f'{src}/**/*.eaf', recursive=True)):
    root = ET.parse(f).getroot(); waktu = {ts.get('TIME_SLOT_ID'): int(ts.get('TIME_VALUE') or 0) for ts in root.iter('TIME_SLOT')}
    for tier in root.iter('TIER'):
        tid = tier.get('TIER_ID') or ''
        if LEWATI.search(tid): continue
        for ann in tier.iter('ALIGNABLE_ANNOTATION'):
            a = waktu.get(ann.get('TIME_SLOT_REF1')); b = waktu.get(ann.get('TIME_SLOT_REF2')); v = ann.find('ANNOTATION_VALUE')
            if a is None or b is None or v is None or not (v.text or '').strip(): continue
            t1 = bersih_v1(v.text, True)
            if not t1 or b <= a: continue
            dur = b - a
            if dur < 2000 or dur > 30000 or len(t1.split()) < 2: continue   # saringan potong_v2 (audio ≥32000 sampel ≈ dur ≥2000 ms)
            t2 = bersih_v2(v.text); turns = 1 if tid.strip().lower() == 'turns' else 0
            k = (norm(t1), dur * 16); kunci[k] += 1
            out.write(f'{norm(t1)}\t{dur * 16}\t{norm(t2)}\t{turns}\n'); n += 1; nturn += turns; nel += t2.count('...')
dup = sum(1 for k, c in kunci.items() if c > 1)
print(f'peta: {n} baris | turns {nturn} | token "..." {nel} | kunci ganda {dup}')
