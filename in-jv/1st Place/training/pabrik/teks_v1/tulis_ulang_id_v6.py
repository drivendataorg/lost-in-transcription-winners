#!/usr/bin/env python3
"""tulis_ulang_id_v6.py — RENCANA-V6 §11 S1: teks Indonesia (kelas id/bumbu) kandidat_v6 ditulis-ulang DETERMINISTIK ke KONTRAK REGISTER
Indonesia dev (otopsi 6 Sep: kandidat kelewat kolokial — banget 27,8 vs dev 8,0; gitu 27 vs 13,6; eh 11,4 vs 0,7; "..." di 97% ujaran vs 34%).
Yang dilakukan (semua berseed, per-teks reproducible):
  1. PENANDA BERLEBIH: tiap kemunculan penanda yang aman dihapus (partikel/adverbia) DIHAPUS dgn peluang p = 1 − dev/kandidat sehingga
     frekuensi akhir ≈ dev. Daftar aman: banget gitu gini eh aja deh udah sih malah loh lho ya tuh nah nih kok dong (hanya bila >1,2× dev).
  2. terus→dan: sebagian 'terus' (berlebih 18,6 vs 12,8) diganti 'dan' (kurang 0,5 vs 13,6) — penghubung narasi, aman semantik kasar.
  3. ELIPSIS: "..." bukan filler dibuang (→ koma) dari sebagian teks sampai porsi ujaran ber-"..." ≈ dev (34%); filler "e..." disampel
     ulang ke ≈ dev per 1.000 kata.
  4. Yang TIDAK bisa diperbaiki deterministik & DILAPORKAN sbg sisa: kalimat tanya (15% vs 33%), ini/apa/atau/kami/'kan yang kurang.
  5. Lint: tabel per 1.000 kata (dev vs sebelum vs sesudah) utk semua penanda, tanda ±20%.
Keluaran: kandidat_id_v6.jsonl (teks_sebelum_id disimpan), contoh_20.jsonl (10 id + 10 bumbu utk telinga user), lint_id_v6.json.
Pakai: tulis_ulang_id_v6.py --kandidat kandidat_v6.jsonl --dev dev_all.jsonl --keluar DIR"""
import argparse, json, random, re, collections, os
ap = argparse.ArgumentParser()
ap.add_argument('--kandidat', required=True); ap.add_argument('--dev', required=True); ap.add_argument('--keluar', required=True)
ap.add_argument('--seed', type=int, default=20260906); ap.add_argument('--kelas', default='id,bumbu')
a = ap.parse_args(); os.makedirs(a.keluar, exist_ok=True)
baca = lambda p: [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
KATA = re.compile(r"[A-Za-zÀ-ÿ']+(?:\.\.\.)?|\.\.\.")
def toks(t): return [w.lower() for w in KATA.findall(t.replace('…', '...'))]
def ref_dev(r):
    if 'ref' in r: return r['ref']
    return re.sub(r'</?[a-z_]+>', '', r['text'].split('<asr_text>', 1)[-1]).strip()
dev = [ref_dev(r) for r in baca(a.dev)]
rows = [r for r in baca(a.kandidat) if r['kelas'] in a.kelas.split(',')]
def per1000(teks_list):
    c = collections.Counter(w for t in teks_list for w in toks(t)); n = sum(c.values())
    return {w: 1000 * v / n for w, v in c.items()}, n, c
F_dev, N_dev, C_dev = per1000(dev)
F_awal, N_awal, C_awal = per1000([r['teks'] for r in rows])
AMAN = ['banget', 'gitu', 'gini', 'eh', 'aja', 'deh', 'udah', 'sih', 'malah', 'loh', 'lho', 'ya', 'tuh', 'nah', 'nih', 'kok', 'dong', 'wah', 'oh', 'yah',
        'maksudku', 'maksudnya']   # 6 Sep 21:40: maksudku/maksudnya = tic koreksi-diri Gemma 8,7 vs dev 0,3.
# 21:58 KOREKSI: pengen/bikin/dapet/tetep/kayak/cuma DIKELUARKAN dari AMAN — itu kata isi (verba/adverbia makna), menghapusnya merusak kalimat
# ("pengen banget deh bisa bikin dadar" → "deh bisa dadar"). Hanya partikel/pengisi yang boleh dihapus.
PANTAU_TAMBAHAN = ['bikin', 'pengen', 'dapet', 'tetep', 'kayak', 'cuma']
PANTAU = AMAN + PANTAU_TAMBAHAN + ['terus', 'dan', 'lagi', 'kan', "'kan", 'ini', 'itu', 'apa', 'atau', 'kami', 'kita', 'aku', 'saya', 'kamu', 'dia', 'nggak', 'enggak', 'gak',
                 'tidak', 'sudah', 'tahu', 'tau', 'sampai', 'sampe', 'pakai', 'pake', 'kalau', 'kalo', 'jadi', 'e...', 'karena', 'soalnya', 'emang', 'gimana', 'kenapa']
# --- 1. peluang hapus per penanda berlebih ---
P_HAPUS = {}
for w in AMAN:
    fa, fd = F_awal.get(w, 0), F_dev.get(w, 0)
    if fa > 1.2 * max(fd, 0.05): P_HAPUS[w] = 1 - fd / fa
# --- 2. terus→dan ---
fa_t, fd_t, fa_d, fd_d = F_awal.get('terus', 0), F_dev.get('terus', 0), F_awal.get('dan', 0), F_dev.get('dan', 0)
P_TERUS_DAN = min(0.5, max(0.0, (fa_t - fd_t) / max(fa_t, 1e-9))) if fa_t > fd_t else 0.0
# --- 2b. saya→aku: dev aku 22,6 vs saya 0,4 per 1.000; kandidat saya 3,6 → sebagian 'saya' diganti 'aku' (register voice-note) ---
fa_s, fd_s = F_awal.get('saya', 0), F_dev.get('saya', 0)
P_SAYA_AKU = max(0.0, 1 - fd_s / fa_s) if fa_s > 1.2 * fd_s else 0.0
# --- 3. elipsis ---
E_FILLER = re.compile(r'\b[Ee]\.\.\.,?\s*')
ada_dots = lambda t: '...' in t.replace('…', '...')
porsi_dev = sum(1 for t in dev if ada_dots(t)) / len(dev)
ids_dots = [r['id'] for r in rows if ada_dots(r['teks'])]
rng0 = random.Random(a.seed); rng0.shuffle(ids_dots)
target_dots = round(porsi_dev * len(rows))
buang_dots = set(ids_dots[target_dots:])   # teks yang "..." non-filler-nya dibuang
f_e_dev = F_dev.get('e...', 0); f_e_awal = F_awal.get('e...', 0)
P_HAPUS_E = 1 - f_e_dev / f_e_awal if f_e_awal > 1.2 * f_e_dev else 0.0
hit = collections.Counter()
def kapital(src, dst): return dst[:1].upper() + dst[1:] if src[:1].isupper() else dst
def tulis_ulang(t, rng, buang_dots_ini):
    t = t.replace('…', '...'); t = re.sub(r'[*_`]+', '', t)   # markdown Gemma (*kata*) dibuang di teks, bukan hanya saat disuarakan
    # filler e... disampel ulang
    if P_HAPUS_E > 0:
        def hapus_e(m):
            if rng.random() < P_HAPUS_E: hit['-e...'] += 1; return ''
            return m.group(0)
        t = E_FILLER.sub(hapus_e, t)
    if buang_dots_ini:
        # "..." bukan filler → koma (atau dibuang di akhir kalimat)
        t2 = re.sub(r'(?<![Ee])\.\.\.(\s*[.!?])', r'\1', t); t2 = re.sub(r'(?<![Ee])\.\.\.\s*$', '.', t2)
        t2 = re.sub(r'(?<![Ee])\.\.\.', ',', t2); t2 = re.sub(r',\s*,', ',', t2)
        if t2 != t: hit['-...'] += 1
        t = t2
    def ganti(m):
        w = m.group(0); lw = w.lower()
        if lw in P_HAPUS and rng.random() < P_HAPUS[lw]: hit[f'-{lw}'] += 1; return ''
        if lw == 'terus' and P_TERUS_DAN > 0 and rng.random() < P_TERUS_DAN: hit['terus→dan'] += 1; return kapital(w, 'dan')
        if lw == 'saya' and P_SAYA_AKU > 0 and rng.random() < P_SAYA_AKU: hit['saya→aku'] += 1; return kapital(w, 'aku')
        return w
    t = re.sub(r"[A-Za-zÀ-ÿ']+", ganti, t)
    # rapikan tanda baca sisa penghapusan: ", ," → ","; ". ," → "."; ", ." → "."; spasi sebelum tanda; koma di awal kalimat
    for _ in range(3):
        t = re.sub(r'\s+([,.!?])', r'\1', t); t = re.sub(r',\s*,', ',', t); t = re.sub(r'(?<!\.)\.\s*,', '.', t); t = re.sub(r',\s*([.!?])', r'\1', t)
        t = re.sub(r'(?<!\.)\.\.(?!\.)', '.', t); t = re.sub(r'([.!?])\s*,\s*', r'\1 ', t); t = re.sub(r'^[,\s]+', '', t); t = re.sub(r'\s{2,}', ' ', t)
    # partikel yatim: '... deh, pengen' / awal kalimat ', deh' → buang partikel yang berdiri sendiri setelah jeda/awal kalimat
    t = re.sub(r'(\.\.\.\s*|(?<!\.)[.!?]\s+|^)(deh|sih|dong|kan|ya|lho|loh|tuh|nah|kok)[,.]\s+', r'\1', t)
    # huruf besar hanya di awal teks dan setelah . ! ? (BUKAN setelah "..." — itu jeda, bukan akhir kalimat)
    t = re.sub(r'(^|(?<!\.)[.!?]\s+)([a-zà-ÿ])', lambda m: m.group(1) + m.group(2).upper(), t)
    return t.strip()
out = []
for r in rows:
    rng = random.Random(f"{a.seed}:id:{r['id']}")
    t = tulis_ulang(r['teks'], rng, r['id'] in buang_dots)
    o = dict(r); o['teks_sebelum_id'] = r['teks']; o['teks'] = t
    if o['kelas'] == 'id' and re.search(r"\b(mangan|tuku|sikil|dolanan|nggawa|mbuang|lha|wis|wes|ora|iki|kuwi|kui|ndak|piye|opo|ono|karo|nggo|iso|isa)\b|[a-z]{4,}(?<!ng)(ne|-e)\b", t.lower()): o['kelas_asal'] = 'id'; o['kelas'] = 'bumbu'; hit['id→bumbu'] += 1
    out.append(o)
F_akhir, N_akhir, C_akhir = per1000([r['teks'] for r in out])
# --- lint ---
def tanya(t): return bool(re.search(r'\b(apa|kenapa|gimana|bagaimana|siapa|kapan|dimana|di mana|berapa|mengapa)\b', t.lower())) or '?' in t
def panjang(T): L = sorted(len(toks(t)) for t in T); return {'p10': L[len(L)//10], 'p50': L[len(L)//2], 'p90': L[9*len(L)//10]}
tabel = []
for w in PANTAU:
    d, b, s = F_dev.get(w, 0), F_awal.get(w, 0), F_akhir.get(w, 0)
    status = 'OK' if (d < 0.5 and s < 1.0) or (d >= 0.5 and 0.8 * d <= s <= 1.2 * d) else ('LEBIH' if s > d else 'KURANG')
    tabel.append({'kata': w, 'dev': round(d, 1), 'sebelum': round(b, 1), 'sesudah': round(s, 1), 'status': status})
lint = {'n_teks': len(out), 'kelas': dict(collections.Counter(r['kelas'] for r in out)),
        'kata': {'dev': N_dev, 'sebelum': N_awal, 'sesudah': N_akhir},
        'panjang': {'dev': panjang(dev), 'sebelum': panjang([r['teks_sebelum_id'] for r in out]), 'sesudah': panjang([r['teks'] for r in out])},
        'elipsis_%ujaran': {'dev': round(100 * porsi_dev), 'sebelum': round(100 * len(ids_dots) / len(rows)), 'sesudah': round(100 * sum(ada_dots(r['teks']) for r in out) / len(out))},
        'tanya_%ujaran': {'dev': round(100 * sum(tanya(t) for t in dev) / len(dev)), 'sebelum': round(100 * sum(tanya(r['teks_sebelum_id']) for r in out) / len(out)), 'sesudah': round(100 * sum(tanya(r['teks']) for r in out) / len(out))},
        'p_hapus': {k: round(v, 2) for k, v in P_HAPUS.items()}, 'p_terus_dan': round(P_TERUS_DAN, 2), 'p_saya_aku': round(P_SAYA_AKU, 2), 'p_hapus_e': round(P_HAPUS_E, 2),
        'ganti_terbanyak': hit.most_common(20), 'tabel': tabel,
        'sisa_tak_terobati': [t['kata'] for t in tabel if t['status'] != 'OK']}
with open(f'{a.keluar}/kandidat_id_v6.jsonl', 'w', encoding='utf-8') as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + '\n')
rngc = random.Random(a.seed + 7)
contoh = []
for k in ('id', 'bumbu'):
    pool = [r for r in out if r['kelas'] == k]; rngc.shuffle(pool); contoh += pool[:10]
with open(f'{a.keluar}/contoh_20.jsonl', 'w', encoding='utf-8') as f:
    for r in contoh: f.write(json.dumps({'id': r['id'], 'kelas': r['kelas'], 'sebelum': r['teks_sebelum_id'], 'sesudah': r['teks']}, ensure_ascii=False) + '\n')
json.dump(lint, open(f'{a.keluar}/lint_id_v6.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in lint.items() if k != 'tabel'}, ensure_ascii=False, indent=1))
print(f"{'kata':10s}{'dev':>7s}{'sebelum':>9s}{'sesudah':>9s}  status")
for t in tabel: print(f"{t['kata']:10s}{t['dev']:7.1f}{t['sebelum']:9.1f}{t['sesudah']:9.1f}  {t['status']}")
