#!/usr/bin/env python3
"""137_cek_skor.py — buka isi keluaran 137_w1_skor.py (ada ≠ utuh): tiap klip n_unit = len(skor) = len(nfr); tiap unit 17 skor; skor berhingga ≤ 0;
minimal satu skor berhingga per unit; cetak ringkasan. Pakai: 137_cek_skor.py <dir keluaran> <dump1,dump2>. Gagal = exit 1."""
import json, sys, os
d, dumps = sys.argv[1], sys.argv[2].split(',')
for nm in dumps:
    n_klip = n_unit = n_none = n_all = 0; peringkat_greedy = 0
    for l in open(os.path.join(d, f'skor_{nm}.jsonl'), encoding='utf-8'):
        r = json.loads(l); n_klip += 1
        assert r['n_unit'] == len(r['skor']) == len(r['nfr']) == len(r['nch']), (nm, r['id'], 'panjang tak konsisten')
        for sk, nf in zip(r['skor'], r['nfr']):
            assert len(sk) == 17, (nm, r['id'], len(sk)); fin = [s for s in sk if s is not None]
            assert fin, (nm, r['id'], 'semua skor tak-hingga'); assert all(s <= 0 for s in fin), (nm, r['id'], 'skor > 0 bukan log-peluang')
            assert nf > 0, (nm, r['id'], 'frame 0')
            n_unit += 1; n_none += sum(s is None for s in sk); n_all += len(sk)
            if sk[0] is not None and sk[0] >= max(fin): peringkat_greedy += 1
    print(f'CEK-SKOR {nm}: klip {n_klip} unit {n_unit} skor {n_all} tak-hingga {n_none} · greedy = skor tertinggi di {peringkat_greedy}/{n_unit} unit', flush=True)
