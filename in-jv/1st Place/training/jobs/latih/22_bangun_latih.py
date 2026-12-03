#!/usr/bin/env python3
"""22_bangun_latih.py — bangun manifest latih turunan di VM dari train_full/train_fold*: (1) --fold nodevval: buang SEMUA baris dev dan klip Jember dari sesi val
(20 sesi v1, data/split_val_sesi.txt) → alat ukur ganda (dev_all 372 + val441) tak pernah dilatih; (2) --weights "sumber:faktor,..." : faktor ≥1 = gandakan baris
(pecahan → subset acak), <1 = subset acak; dev tak disentuh kecuali disebut. (3) --val: tulis val441.jsonl (Jember sesi val, unik per id) untuk eval.
Sanity nyaring: jumlah baris dev/val yang dibuang harus persis; tanpa fallback. Pakai: 22_bangun_latih.py --fold nodevval|full|A|B [--weights ...] --out train_x.jsonl --val val441.jsonl"""
import argparse, collections, json, os, random, sys
ap = argparse.ArgumentParser(); ap.add_argument('--fold', required=True); ap.add_argument('--weights', default=''); ap.add_argument('--out', default=''); ap.add_argument('--val', default='')
ap.add_argument('--gandakan', default='', help='7 Sep (RENCANA-V7 langkah 3): "sumber1+sumber2:faktor:kata1+kata2+..." → baris dari sumber itu yang ref-nya memuat salah satu kata (batas kata) digandakan ×faktor (faktor bulat ≥2); baris lain utuh')
ap.add_argument('--valses', default='4,6,14,22,37,38,43,61,74,80,81,85,96,110,111,134,154,163,168,195,201'); ap.add_argument('--mdir', default=None);   # default $LIT_DATA/manifest (was on the VM data disk) ap.add_argument('--seed', type=int, default=1234)
a = ap.parse_args(); rng = random.Random(a.seed); VS = set(a.valses.split(','))
if a.mdir is None:
    if not os.environ.get('LIT_DATA'): sys.exit('LIT_DATA is not set: pass --mdir or export LIT_DATA (working folder of the jobs)')
    a.mdir = os.path.join(os.environ['LIT_DATA'], 'manifest')
src = f"{a.mdir}/train_full.jsonl" if a.fold in ('nodevval', 'full', 'nodev') else f"{a.mdir}/train_fold{a.fold}.jsonl"
rows = [json.loads(l) for l in open(src, encoding='utf-8')]; n0 = collections.Counter(r['sumber'] for r in rows)
def sesi(r): return r['id'].split('_')[0]
if a.val:
    seen = set(); val = []
    for r in rows:
        if r['sumber'] == 'jember' and sesi(r) in VS and r['id'] not in seen: seen.add(r['id']); val.append(r)
    assert 400 <= len(val) <= 460, f'val441 aneh: {len(val)}'
    with open(a.val, 'w', encoding='utf-8') as f:
        for r in val: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'val441: {len(val)} klip Jember dari {len(VS)} sesi → {a.val}', flush=True)
if a.out:
    if a.fold in ('nodevval', 'nodev'):
        nd = sum(1 for r in rows if r['sumber'] == 'dev'); rows = [r for r in rows if r['sumber'] != 'dev']; assert nd >= 372 and nd % 372 == 0, f'dev dibuang {nd}'
        if a.fold == 'nodevval':
            nv = sum(1 for r in rows if r['sumber'] == 'jember' and sesi(r) in VS); rows = [r for r in rows if not (r['sumber'] == 'jember' and sesi(r) in VS)]; assert 400 <= nv <= 460, f'val dibuang {nv}'
            print(f'nodevval: dev dibuang {nd}, Jember sesi val dibuang {nv}', flush=True)
    if a.weights:
        by = collections.defaultdict(list)
        for r in rows: by[r['sumber']].append(r)
        for spec in a.weights.split(','):
            s, f = spec.split(':'); f = float(f); assert s in by, f'sumber {s} tidak ada di manifest'
            L = by[s]; k = int(f); frac = f - k; out = L * k + rng.sample(L, int(round(frac * len(L))))
            print(f'bobot {s}: {len(L)} → {len(out)} (×{f})', flush=True); by[s] = out
        rows = [r for L in by.values() for r in L]
    if a.gandakan:
        import re
        sumber, faktor, kata = a.gandakan.split(':'); S = set(sumber.split('+')); F = int(faktor); K = set(kata.split('+')); assert F >= 2 and K and S
        for s in S: assert any(r['sumber'] == s for r in rows), f'sumber {s} tidak ada di manifest'
        def ref_of(r): return (r.get('ref') or re.sub(r'</?[a-z_]+>', '', (r.get('text') or '').split('<asr_text>', 1)[-1])).lower()
        kena = [r for r in rows if r['sumber'] in S and any(w in K for w in re.findall(r"[a-zé']+", ref_of(r)))]
        assert len(kena) >= 100, f'gandakan: hanya {len(kena)} baris kena (kata: {sorted(K)})'
        rows = rows + kena * (F - 1)
        print(f"gandakan {sorted(S)} ×{F} utk kata {sorted(K)}: {len(kena)} baris kena → +{len(kena) * (F - 1)} baris", flush=True)
    rng.shuffle(rows); n1 = collections.Counter(r['sumber'] for r in rows)
    with open(a.out, 'w', encoding='utf-8') as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('komposisi sebelum', dict(n0), '\nkomposisi sesudah', dict(n1), f'\n→ {a.out} ({len(rows)} baris)', flush=True)
