#!/usr/bin/env python3
"""Metrik MUTU teks sintetis vs devset (deterministik) — jawaban atas kekhawatiran user 5 Sep: "bisa jadi LLM menulis
teks Jawa generik". Diukur, bukan ditebak:
  1. kaya_jv     : kata Jawa unik (jv_ish, di luar devset+id50k) per 100 teks  (run-4 acuan: 204/277 = 73,6)
  2. generik_jv  : porsi token Jawa yang ditutupi 30 kata Jawa tersering (makin tinggi = makin generik) — dibandingkan angka devset
  3. filler/100 kata (ya, gitu, terus, nah, e, kayak, sih, kan, loh/lho) vs devset
  4. panjang rerata kata vs devset (devset ≈47)
  5. sebaran rasio-jv per ember (0 / 0-5% / 5-15% / 15-30% / >30%) vs devset
  6. TTR (type-token ratio) kandidat vs devset pada 10rb token pertama (dinormalkan)
Pakai: mutu.py --kandidat kandidat.jsonl [...] --dev dev.jsonl --id50k id_50k.txt [--json keluar.json]"""
import argparse, json, re, collections

ap = argparse.ArgumentParser()
ap.add_argument('--kandidat', nargs='+', required=True)
ap.add_argument('--dev', required=True)
ap.add_argument('--id50k', required=True)
ap.add_argument('--json', default=None)
a = ap.parse_args()

JV = {'nek','soale','ora','wis','iso','karo','ngono','kuwi','iki','opo','piye','sing','ning','ndek','tak','nggo','yo','wes','koyo','iku','dhewe','sampeyan','awak','arep','mbok','luwih','durung','ape','udu','sik','mung','isih','dinggo',
      'wong','lan','kanggo','saka','banjur','uga','gawe','dolan','dolanan','ngendi','kepiye','pisan','sampek','nganti','nduwe','ojo','isa','ono','ngarepke','matur','nuwun','ndhuk','cah',
      'ngunu','ngene','sopo','sepira','pira','regane','tuku','adol','tandur','pari','wedi','isin','luwe','ngelak','udan'}
FILLER = {'ya','gitu','terus','nah','e','kayak','sih','kan','loh','lho','tuh','gini'}
tok = lambda t: [w.replace('é', 'e') for w in re.findall(r"[a-zé']+", t.lower())]
ID50K = set(l.split()[0] for l in open(a.id50k, encoding='utf-8'))
def jv_ish(w):
    if w in JV: return True
    if 'dh' in w or 'th' in w: return True
    if len(w) > 4 and (w.endswith('ake') or w.endswith('ke') or w.endswith('ne') or w.endswith('e')): return True
    return False

dev = [re.sub(r'</?[a-z_]+>', '', json.loads(l)['text'].split('<asr_text>', 1)[-1]).strip() for l in open(a.dev, encoding='utf-8')]
dev_vocab = set(w for t in dev for w in tok(t))
kand = []
for p in a.kandidat:
    for l in open(p, encoding='utf-8'): kand.append(json.loads(l)['teks'])

def ember(r):
    return '0' if r == 0 else '0-5' if r < 0.05 else '5-15' if r < 0.15 else '15-30' if r < 0.30 else '>30'
def profil(teks_list, nama):
    toks = [tok(t) for t in teks_list]
    semua = [w for ws in toks for w in ws]
    jv_tok = [w for w in semua if w in JV or (w not in ID50K and jv_ish(w) and len(w) > 3)]
    c = collections.Counter(jv_tok); top30 = sum(v for _, v in c.most_common(30))
    filler = sum(1 for w in semua if w in FILLER)
    rasio = [sum(1 for w in ws if w in JV) / max(len(ws), 1) for ws in toks]
    emb = collections.Counter(ember(r) for r in rasio)
    n = len(teks_list)
    ttr_tok = semua[:10000]
    out = {'n_teks': n, 'panjang_rerata': round(len(semua) / max(n, 1), 1),
           'filler_per_100kata': round(100 * filler / max(len(semua), 1), 2),
           'generik_jv_top30': round(top30 / max(len(jv_tok), 1), 3), 'token_jv': len(jv_tok), 'jv_unik': len(c),
           'ttr_10k': round(len(set(ttr_tok)) / max(len(ttr_tok), 1), 3),
           'ember_rasio_jv_%': {k: round(100 * emb[k] / max(n, 1)) for k in ('0', '0-5', '5-15', '15-30', '>30')}}
    if nama == 'kandidat':
        baru = set(w for w in jv_tok if w not in dev_vocab)
        out['kaya_jv_baru_per_100teks'] = round(100 * len(baru) / max(n, 1), 1); out['jv_baru_total'] = len(baru)
        out['top10_jv'] = [w for w, _ in c.most_common(10)]
    return out

hasil = {'devset': profil(dev, 'devset'), 'kandidat': profil(kand, 'kandidat')}
d, k = hasil['devset'], hasil['kandidat']
hasil['vonis_generik'] = ('GENERIK' if k['generik_jv_top30'] > d['generik_jv_top30'] + 0.10 else 'OK')
hasil['catatan'] = ('generik_jv_top30 kandidat > devset+0,10 → kosakata Jawa terlalu terpusat pada kata fungsi'
                    if hasil['vonis_generik'] == 'GENERIK' else 'sebaran kosakata Jawa setara/lebih kaya dari devset')
print(json.dumps(hasil, ensure_ascii=False, indent=1))
if a.json: json.dump(hasil, open(a.json, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
