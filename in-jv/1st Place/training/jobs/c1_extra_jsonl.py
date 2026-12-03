#!/usr/bin/env python3
"""c1_extra_jsonl.py — ubah manifest collage jadi manifest FORMAT-EXTRA yang diterima t0_varian0.sh.
Masuk: <manifest.jsonl dari 40_collage>  Keluar: <collage_train.jsonl> dgn audio berjalur 'collage/<berkas>'."""
import json, sys
masuk, keluar = sys.argv[1], sys.argv[2]
out = []
for l in open(masuk, encoding='utf-8'):
    if not l.strip(): continue
    r = json.loads(l)
    t = r.get('text_raw') or r.get('text') or ''
    out.append({'id': r['id'], 'sumber': 'collage', 'audio': 'collage/' + r['audio'].split('/')[-1],
                'text_raw': t, 'text': t, 'tag': 'campur'})
assert out, 'manifest kosong'
assert not any(x['sumber'] == 'dev' for x in out), 'bocor dev'
with open(keluar, 'w', encoding='utf-8') as f:
    for x in out: f.write(json.dumps(x, ensure_ascii=False) + '\n')
print('jsonl', len(out), flush=True)
