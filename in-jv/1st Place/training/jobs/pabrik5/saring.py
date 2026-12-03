#!/usr/bin/env python3
"""Penyaring pabrik teks v1 (deterministik, tanpa acak): parse keluaran → lint ortografi/gaya →
cek kelas via rasio-jv → dedup 4-gram (antar-kandidat DAN vs devset) → kandidat.jsonl + laporan angka.
Reproduksi: python3 saring.py --keluaran <dir> --prompts prompts.jsonl --dev dev_all.jsonl --hasil kandidat.jsonl"""
import argparse, glob, json, os, re

ap = argparse.ArgumentParser()
ap.add_argument('--keluaran', required=True)
ap.add_argument('--prompts', required=True)
ap.add_argument('--dev', required=True)
ap.add_argument('--hasil', required=True)
ap.add_argument('--lama', default=None, help='kandidat run sebelumnya: dedup lintas-run (kecuali kelas jawakan yang memang menerjemahkan teks lama)')
a = ap.parse_args()

JV = {'nek','soale','ora','wis','iso','karo','ngono','kuwi','iki','opo','piye','sing','ning','ndek','tak','nggo','yo','wes','koyo','iku','dhewe','sampeyan','awak','arep','mbok','luwih','durung','ape','udu','sik','mung','isih','dinggo','mengko','angel','dadi','larang','po','seneng','ndelok','ngerti','omah','bocah','gede','cilik','akeh','sithik','saiki','sesuk','wingi','bengi','esuk','awan','sore','mangan','ngombe','turu','lunga','teka','mulih','nggawe','duwe','entuk','melu','ketemu','crito','jare','pancen','tenan','malah','meneh','wae','ae','kabeh','dewe',
      # perluasan 4 Sep (audit keluaran jv: banyak kata jv sahih tak terdaftar → kelas jv tertolak tak adil);
      # HANYA kata tak-ambigu dgn Indonesia informal:
      'wong','lan','kanggo','saka','banjur','uga','gawe','dolan','dolanan','ngendi','kepiye','pisan','sampek',
      'nganti','nduwe','ojo','isa','ono','ngarepke','matur','nuwun','ndhuk','cah',
      'ngunu','ngene','sopo','sepira','pira','regane','tuku','adol',
      'tandur','pari','wedi','isin','luwe','ngelak','udan'}
tok = lambda t: [w.replace('é', 'e') for w in re.findall(r"[a-zé']+", t.lower())]   # normal-é: barangé==barange
def rasio_jv(t):
    ws = tok(t); return sum(1 for w in ws if w in JV) / max(len(ws), 1)
def ngram4(t):
    ws = tok(t); return set(tuple(ws[i:i+4]) for i in range(len(ws)-3))

meta = {json.loads(l)['id']: json.loads(l) for l in open(a.prompts, encoding='utf-8')}
dev = [re.sub(r'</?[a-z_]+>', '', json.loads(l)['text'].split('<asr_text>',1)[-1]).strip() for l in open(a.dev, encoding='utf-8')]
dev_ng = set()
for t in dev: dev_ng |= ngram4(t)
dev_vocab = set(w for t in dev for w in tok(t))   # utk metrik pengayaan (mandat user: kata di LUAR devset)
# mandat user 4 Sep (dipertajam): emasnya = KATA JAWA baru (kerja/benda). Deteksi jv utk kata konten:
# bukan kata id umum (daftar 50k) + morfologi jv (akhiran -ake/-ke/-ne/-e, digraf dh/th) atau ada di JV.
import os
_idp = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'id_50k.txt')
ID50K = set(l.split()[0] for l in open(_idp, encoding='utf-8')) if os.path.exists(_idp) else set()
def jv_ish(w):
    if w in JV: return True
    if 'dh' in w or 'th' in w: return True
    if len(w) > 4 and (w.endswith('ake') or w.endswith('ke') or w.endswith('ne') or w.endswith('e')): return True
    return False
def kata_jv_baru(ws):
    return sorted(set(w for w in ws if w not in dev_vocab and w not in ID50K and len(w) > 3 and jv_ish(w)))

BATAS = dict(kata_min=28, kata_maks=70, jaccard_maks=0.35, dev_tumpang_maks=0.30)
KELAS_CEK = {'id': lambda r, nj: nj == 0, 'bumbu': lambda r, nj: 1 <= nj <= 3,
             'campur': lambda r, nj: 0.04 <= r <= 0.22, 'jv': lambda r, nj: r >= 0.22,
             # run-2 (4 Sep): kuota berat-jawa
             'jvberat': lambda r, nj: 0.14 <= r <= 0.40, 'jvpendek': lambda r, nj: r >= 0.22,
             'jawakan': lambda r, nj: r >= 0.18,
             # run-7 (27 Sep): bumbu2 = 2–4 kata Jawa/ujaran (prompt seed_prompts_run7); kelas tak dikenal = gagal nyaring (KeyError 17p50)
             'bumbu2': lambda r, nj: 2 <= nj <= 5}
KATA_MIN_KELAS = {'jvpendek': 16, 'jawakan': 22}
KATA_MAKS_KELAS = {'jvpendek': 40}
tolak = {k: 0 for k in ('parse','panjang','digit','lho','kelas','tiru_dev','duplikat','duplikat_lama')}
terima, ng_terima = [], []
ng_lama = []
if a.lama:
    for l in open(a.lama, encoding='utf-8'):
        ng_lama.append(ngram4(json.loads(l)['teks']))
for f in sorted(glob.glob(os.path.join(a.keluaran, '*.txt'))):
    pid = os.path.basename(f)[:-4]; m = meta.get(pid, {})
    for baris in open(f, encoding='utf-8', errors='replace'):
        mt = re.match(r'\s*\d+[.)]\s+(..*)', baris)
        if not mt: continue
        t = mt.group(1).strip()
        nw = len(t.split())
        kls = m.get('kelas', 'campur')
        kmin = KATA_MIN_KELAS.get(kls, BATAS['kata_min']); kmaks = KATA_MAKS_KELAS.get(kls, BATAS['kata_maks'])
        if not (kmin <= nw <= kmaks): tolak['panjang'] += 1; continue
        if re.search(r'\d', t): tolak['digit'] += 1; continue
        if re.search(r'\btho\b', t.lower()): tolak['lho'] += 1; continue   # 4 Sep: larangan lho/loh DICABUT (devset: loh 28x + lho 12x; larangan lama membantai 51 kandidat jv sah)
        r = rasio_jv(t); nj = sum(1 for w in tok(t) if w in JV)
        if not KELAS_CEK[m.get('kelas','campur')](r, nj): tolak['kelas'] += 1; continue
        ng = ngram4(t)
        if ng and len(ng & dev_ng) / len(ng) > BATAS['dev_tumpang_maks']: tolak['tiru_dev'] += 1; continue
        if any(len(ng & g) / max(len(ng | g), 1) > BATAS['jaccard_maks'] for g in ng_terima): tolak['duplikat'] += 1; continue
        if kls != 'jawakan' and any(len(ng & g) / max(len(ng | g), 1) > BATAS['jaccard_maks'] for g in ng_lama): tolak['duplikat_lama'] += 1; continue
        ws = tok(t)
        baru = sorted(set(w for w in ws if w not in dev_vocab))
        jvbaru = kata_jv_baru(ws)
        terima.append({'id': f'{pid}_{len(terima):03d}', 'kelas': m.get('kelas'), 'topik': m.get('topik'),
                       'sudut': m.get('sudut'), 'seed': m.get('seed'), 'rasio_jv': round(r, 3), 'kata': nw,
                       'n_kata_baru': len(baru), 'kata_baru': baru[:12],
                       'n_jv_baru': len(jvbaru), 'jv_baru': jvbaru[:12], 'teks': t})
        ng_terima.append(ng)
with open(a.hasil, 'w', encoding='utf-8') as o:
    for k in terima: o.write(json.dumps(k, ensure_ascii=False) + '\n')
from collections import Counter
print('DITERIMA:', len(terima), dict(Counter(k['kelas'] for k in terima)))
print('DITOLAK :', {k: v for k, v in tolak.items() if v})
kosakata = set(w for k in terima for w in tok(k['teks']))
baru_total = kosakata - dev_vocab
tanpa_baru = sum(1 for k in terima if k['n_kata_baru'] == 0)
print(f'kosakata kandidat: {len(kosakata)} (devset: {len(dev_vocab)})')
print(f'PENGAYAAN: {len(baru_total)} kata TIDAK ADA di devset ({len(baru_total)/max(len(kosakata),1):.0%} vocab kandidat); '
      f'{tanpa_baru}/{len(terima)} kandidat tanpa kata baru')
jvb_total = sorted(set(w for k in terima for w in kata_jv_baru(tok(k['teks']))))
print(f'PENGAYAAN-JAWA: {len(jvb_total)} kata JAWA baru (di luar devset+id50k); contoh: {jvb_total[:15]}')
