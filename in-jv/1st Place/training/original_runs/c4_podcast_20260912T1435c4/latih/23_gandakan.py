#!/usr/bin/env python3
"""23_gandakan.py — RENCANA-V7 langkah 3 (7 Sep 2026): gandakan baris manifest latih dari sumber AUDIO ASLI yang ref-nya memuat kata kelas
BENTUK-CEPAT (fakta penutur 7 Sep: kui/ki/gak/wes = bentuk tempo cepat, hanya terpelajari dari audio asli). Dipakai SETELAH semua tahap manifest
t0 (batas, EXTRA, saring) sehingga satu-satunya perubahan vs resep pembanding = baris ganda. Deterministik (urutan dijaga, salinan disisipkan acak berseed).
Spek: "sumber1+sumber2:faktor:kata1+kata2+..." → baris sumber itu yang memuat salah satu kata (batas kata) ditulis ×faktor. Tanpa fallback: <100 baris kena = gagal.
Pakai: 23_gandakan.py --masuk train_x.jsonl --keluar train_x_g.jsonl --spek "jember+cv_jv:2:kui+kuwi+ki+iki+gak+nggak+enggak+wes+wis" [--seed 20260908]"""
import argparse, json, re, random, collections
ap = argparse.ArgumentParser(); ap.add_argument('--masuk', required=True); ap.add_argument('--keluar', required=True); ap.add_argument('--spek', required=True); ap.add_argument('--seed', type=int, default=20260908)
a = ap.parse_args(); rng = random.Random(a.seed)
sumber, faktor, kata = a.spek.split(':'); S = set(sumber.split('+')); F = int(faktor); K = set(kata.split('+')); assert F >= 2 and K and S
rows = [json.loads(l) for l in open(a.masuk, encoding='utf-8') if l.strip()]
for s in S: assert any(r.get('sumber') == s for r in rows), f'sumber {s} tidak ada di manifest'
def ref_of(r): return (r.get('ref') or re.sub(r'</?[a-z_]+>', '', (r.get('text') or '').split('<asr_text>', 1)[-1])).lower()
kena = [r for r in rows if r.get('sumber') in S and any(w in K for w in re.findall(r"[a-zé']+", ref_of(r)))]
assert len(kena) >= 100, f'gandakan: hanya {len(kena)} baris kena (kata {sorted(K)})'
tambah = kena * (F - 1); rng.shuffle(tambah)
out = list(rows)
for r in tambah: out.insert(rng.randrange(len(out) + 1), r)
with open(a.keluar, 'w', encoding='utf-8') as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + '\n')
c0 = collections.Counter(r['sumber'] for r in rows); c1 = collections.Counter(r['sumber'] for r in out)
print(f"gandakan {sorted(S)} ×{F} kata {sorted(K)}: kena {len(kena)} → +{len(tambah)} baris; {len(rows)} → {len(out)}; per sumber: " + ', '.join(f'{s} {c0[s]}→{c1[s]}' for s in sorted(c1)), flush=True)
