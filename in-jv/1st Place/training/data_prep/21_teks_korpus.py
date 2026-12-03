"""21_teks_korpus: korpus TEKS-SAJA untuk adaptasi decoder (text denoising, §K1.3). Sumber: SLR35 penuh (185k, baca standar → normalisasi ejaan murni), SLR41, Jember-saring,
CV-jv spontan, CV-id validated (Indonesia, penyeimbang). Keluaran: v2/data/manifest/teks_korpus.jsonl {text, tag, sumber} (dev TIDAK dimasukkan di sini — dev-latih ditambah per fold di VM)."""
import csv, json, random, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); ROOT = Path(__file__).resolve().parents[2]
import importlib.util; spec = importlib.util.spec_from_file_location('m20', Path(__file__).parent / '20_manifest.py')
# pakai fungsi normalisasi yang sama dgn 20_manifest tanpa menjalankan skripnya: salin definisi
src = open(Path(__file__).parent / '20_manifest.py', encoding='utf-8').read(); ns = {}
ns['__file__'] = str(Path(__file__).resolve().parent / '20_manifest.py'); exec(src.split('def tulis(')[0].split("rng = random.Random(SEED)")[0], ns)   # DIAK, bersih_umum, jawa, RACUN, SEED
bersih_umum, jawa, RACUN, SEED = ns['bersih_umum'], ns['jawa'], ns['RACUN'], ns['SEED']
rng = random.Random(SEED); out = []; n = {}
for l in open(ROOT / 'data_slr35/utt_spk_text.tsv', encoding='utf-8'):
    p = l.rstrip('\n').split('\t')
    if len(p) >= 3:
        t = jawa(bersih_umum(p[2])); 
        if t: out.append({'text': t, 'tag': 'Javanese', 'sumber': 'slr35'})
for sub in ('jv_id_male', 'jv_id_female'):
    for l in open(ROOT / f'data_slr41/{sub}/line_index.tsv', encoding='utf-8'):
        p = l.rstrip('\n').split('\t')
        if len(p) >= 2:
            t = jawa(bersih_umum(p[-1])); 
            if t: out.append({'text': t, 'tag': 'Javanese', 'sumber': 'slr41'})
for fn in ('latih_ref.tsv', 'val_ref.tsv'):
    for l in open(ROOT / 'data' / fn, encoding='utf-8'):
        if '\t' not in l: continue
        t = jawa(bersih_umum(l.rstrip('\n').split('\t', 1)[1]))
        if t and not (set(re.findall(r"[a-z']+", t.lower())) & RACUN): out.append({'text': t, 'tag': rng.choice(['Indonesian', 'Javanese']), 'sumber': 'jember'})
for r in csv.DictReader(open(ROOT / 'v2/data/raw/sps-corpus-4.0-2026-06-12-jv/ss-corpus-jv.tsv', encoding='utf-8'), delimiter='\t'):
    if r['transcription'].strip(): out.append({'text': jawa(bersih_umum(r['transcription'])), 'tag': 'Javanese', 'sumber': 'cv_jv'})
cvd = ROOT / 'v2/data/raw/cv-corpus-26.0-2026-06-12/id'   # as in 20_manifest.py
seen = set()
for r in csv.DictReader(open(f'{cvd}/validated.tsv', encoding='utf-8'), delimiter='\t'):
    s = r['sentence'].strip()
    if s and s not in seen: seen.add(s); out.append({'text': bersih_umum(s), 'tag': 'Indonesian', 'sumber': 'cv_id'})
rng.shuffle(out)
with open(ROOT / 'v2/data/manifest/teks_korpus.jsonl', 'w', encoding='utf-8') as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + '\n'); n[r['sumber']] = n.get(r['sumber'], 0) + 1
print('teks_korpus:', len(out), n)
