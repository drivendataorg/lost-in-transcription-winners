"""20_manifest: bangun manifest TEKS (lokal, CPU) untuk varian 0 — satu jsonl per sumber, path audio relatif ke $LIT_DATA/raw di VM (dipetakan oleh d1_prep).
Normalisasi ke gaya referensi hanya kelas ejaan MURNI (keputusan linguistik user 26–27 Agu): diakritik → e, dh/th → d/t (sumber Jawa), x_letter → huruf kapital,
kurung/tag dibuang. TIDAK disentuh: wes/wis, gak/nggak, kui/kuwi, a/o (beda bunyi/ tak terprediksi = urusan model). Jember: buang ujaran berkata Jatim-khas.
Tag bahasa (format asli Qwen3-ASR 'language X<asr_text>'): dev→Indonesian; Jember 50/50 Indonesian/Javanese (seed); SLR35/41/CV-jv→Javanese; CV-id→Indonesian.
Keluaran: v2/data/manifest/<sumber>.jsonl {id, sumber, audio, text_raw, text, tag, dur_ms?, convo?, speaker?} + RINGKASAN.md. Tanpa fallback: sumber hilang → exception."""
import csv, json, random, re, unicodedata, sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / 'v2/data/manifest'; OUT.mkdir(parents=True, exist_ok=True)
SEED = 20260827; N_SLR35 = 8000; N_CVID = 4000
RACUN = {'kon', 'koen', 'peno', 'rek', 'cak', 'mari', 'ngunu'}          # Jatim-khas / homograf beracun (catatan/dialek-jateng-jatim.md)
DIAK = str.maketrans({'è': 'e', 'é': 'e', 'ê': 'e', 'ě': 'e', 'È': 'E', 'É': 'E', 'Ê': 'E', 'ō': 'o', 'ā': 'a', '’': "'", '‘': "'", '“': '"', '”': '"'})
def bersih_umum(t):
    t = unicodedata.normalize('NFC', t).translate(DIAK)
    t = re.sub(r'\[[^\]]*\]', ' ', t); t = re.sub(r'\(\?+\)', ' ', t)          # tag/kurung dibuang
    return re.sub(r'\s+', ' ', t).strip()
def jawa(t):   # sumber Jawa: dh→d, th→t (dev: 27 vs ratusan tanpa h); huruf eja x_letter → kapital, gabung berurutan
    t = re.sub(r'\b([a-z])_letter\b', lambda m: m.group(1).upper(), t)           # SLR41: huruf dieja
    t = re.sub(r'\b([a-z]+)_(nou|prep|adj|adv|vrb|verb|conj)\b', r'\1', t)        # SLR41: tag kelas kata (homograf TTS) dibuang
    t = re.sub(r'\b([A-Z])(\s([A-Z]))+\b', lambda m: m.group(0).replace(' ', ''), t)   # "P T" → "PT"
    t = re.sub(r'dh', 'd', t); t = re.sub(r'Dh', 'D', t); t = re.sub(r'th', 't', t); t = re.sub(r'Th', 'T', t)
    return t
def tulis(nama, rows):
    with open(OUT / f'{nama}.jsonl', 'w', encoding='utf-8') as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    return len(rows)
rng = random.Random(SEED); ringkas = []
# --- dev (372; fold = convo_id) ---
rows = []
for r in csv.DictReader(open(ROOT / 'devset/indonesian_dev/metadata.tsv', encoding='utf-8'), delimiter='\t'):
    rows.append({'id': r['audio_filename'][:-4], 'sumber': 'dev', 'audio': f"devset/indonesian_dev/clips/{r['audio_filename']}", 'text_raw': r['transcript'],
                 'text': r['transcript'].strip(), 'tag': 'Indonesian', 'convo': r['convo_id'], 'speaker': r['speaker'], 'lang': r['language']})
assert len(rows) == 372; ringkas.append(('dev', tulis('dev', rows), 'referensi apa adanya (target gaya); fold = convo 2 (78) / 5 (294)'))
# --- Jember (latih 6226 + val 453), saring kata beracun ---
rows = []; buang = Counter()
for fn in ('latih_ref.tsv', 'val_ref.tsv'):
    for l in open(ROOT / 'data' / fn, encoding='utf-8'):
        if '\t' not in l: continue
        wav, t = l.rstrip('\n').split('\t', 1); raw = t; t = jawa(bersih_umum(t))
        toks = set(re.findall(r"[a-z']+", t.lower()))
        if toks & RACUN: buang[next(iter(toks & RACUN))] += 1; continue
        if not t: buang['kosong'] += 1; continue
        rows.append({'id': wav[:-4], 'sumber': 'jember', 'audio': f'jember/{wav}', 'text_raw': raw, 'text': t, 'tag': rng.choice(['Indonesian', 'Javanese'])})
ringkas.append(('jember', tulis('jember', rows), f'dibuang {sum(buang.values())}: {dict(buang)}'))
# --- SLR35 subset acak (baca, standar; 185k) ---
allr = [l.rstrip('\n').split('\t') for l in open(ROOT / 'data_slr35/utt_spk_text.tsv', encoding='utf-8') if l.count('\t') >= 2]
rng2 = random.Random(SEED); rng2.shuffle(allr); rows = []
for uid, spk, t in allr[:N_SLR35]:
    tt = jawa(bersih_umum(t)); 
    if tt: rows.append({'id': uid, 'sumber': 'slr35', 'audio': f'slr35/data/{uid[:2]}/{uid}.flac', 'text_raw': t, 'text': tt, 'tag': 'Javanese', 'speaker': spk})
ringkas.append(('slr35', tulis('slr35', rows), f'subset {N_SLR35} dari {len(allr)} (seed {SEED})'))
# --- SLR41 (TTS-grade, Yogya) ---
rows = []
for sub in ('jv_id_male', 'jv_id_female'):
    for l in open(ROOT / f'data_slr41/{sub}/line_index.tsv', encoding='utf-8'):
        p = l.rstrip('\n').split('\t')
        if len(p) < 2: continue                                   # female: 2 kolom (id, teks); male: 3 kolom (id, uuid, teks)
        uid, t = p[0], p[-1]; tt = jawa(bersih_umum(t))
        if tt: rows.append({'id': uid, 'sumber': 'slr41', 'audio': f'slr41/{sub}/wavs/{uid}.wav', 'text_raw': t, 'text': tt, 'tag': 'Javanese', 'speaker': sub})
ringkas.append(('slr41', tulis('slr41', rows), 'semua; x_letter → huruf kapital'))
# --- CV-jv spontan 4.0 (221 klip bertranskrip) ---
rows = []
for r in csv.DictReader(open(ROOT / 'v2/data/raw/sps-corpus-4.0-2026-06-12-jv/ss-corpus-jv.tsv', encoding='utf-8'), delimiter='\t'):
    if not r['transcription'].strip(): continue
    tt = jawa(bersih_umum(r['transcription']))
    rows.append({'id': f"cvjv_{r['audio_id']}", 'sumber': 'cv_jv', 'audio': f"cv_jv/audios/{r['audio_file']}", 'text_raw': r['transcription'], 'text': tt, 'tag': 'Javanese', 'dur_ms': int(r['duration_ms']), 'speaker': r['client_id'][:8]})
ringkas.append(('cv_jv', tulis('cv_jv', rows), 'spontan; semua yang bertranskrip'))
# --- CV-id subset (penyeimbang Indonesia) ---
cvd = ROOT / 'v2/data/raw/cv-corpus-26.0-2026-06-12/id'   # Common Voice Scripted 26.0 Indonesian, extracted (README, step 0)
dur = {r['clip']: int(r['duration[ms]']) for r in csv.DictReader(open(f'{cvd}/clip_durations.tsv', encoding='utf-8'), delimiter='\t')}
allv = [r for r in csv.DictReader(open(f'{cvd}/validated.tsv', encoding='utf-8'), delimiter='\t') if r['sentence'].strip()]
rng3 = random.Random(SEED); rng3.shuffle(allv); rows = []
for r in allv[:N_CVID]:
    rows.append({'id': r['path'][:-4], 'sumber': 'cv_id', 'audio': f"cv_id/clips/{r['path']}", 'text_raw': r['sentence'], 'text': bersih_umum(r['sentence']), 'tag': 'Indonesian', 'dur_ms': dur.get(r['path']), 'speaker': r['client_id'][:8]})
ringkas.append(('cv_id', tulis('cv_id', rows), f'subset {N_CVID} dari {len(allv)} validated (seed {SEED})'))
# --- ringkasan ---
L = ['# Manifest teks varian 0 (20_manifest.py)', '', '| sumber | n | catatan |', '|---|---|---|'] + [f'| {a} | {b} | {c} |' for a, b, c in ringkas]
L += ['', 'FLEURS-id: dibangun di VM oleh d1_prep (unduh HF). Durasi & verifikasi audio: d1_prep. Tag: dev Indonesian; jember 50/50; slr35/41/cv_jv Javanese; cv_id Indonesian.']
open(OUT / 'RINGKASAN.md', 'w', encoding='utf-8').write('\n'.join(L) + '\n'); print('\n'.join(L))
