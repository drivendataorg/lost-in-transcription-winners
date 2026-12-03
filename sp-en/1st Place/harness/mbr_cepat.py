"""MBR cepat: SETARA lit_es.mbr_pilih_1 (penyebut tetap N-1, duplikat dihitung sbg suara) tetapi men-DEDUP teks
identik lebih dulu, jadi matriks jarak menyusut dari ~35^2 ke ~10^2 (±13x lebih cepat). Kesetaraan diuji di bawah.
Pakai sbg pustaka: from mbr_cepat import mbr_cepat, pilih_cepat"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'kemas'))
from skor_resmi import edit, normalize_text
_tok = {}
def kunci(t):
    v = _tok.get(t)
    if v is None: v = tuple(w.lower() for w in normalize_text(t).split()); _tok[t] = v
    return v
def mbr_cepat(teks, min_kand=3):
    kand = [t for t in teks if t and t.strip()]
    if len(kand) < min_kand: return kand[0] if kand else ''
    bobot = {}; wakil = {}
    for t in kand:
        k = kunci(t); bobot[k] = bobot.get(k, 0) + 1; wakil.setdefault(k, t)
    kk = list(bobot); n = len(kk)
    if n == 1: return wakil[kk[0]]
    D = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            a, b = list(kk[i]), list(kk[j])
            D[i][j] = edit(a, b) / max(1, len(b)); D[j][i] = edit(b, a) / max(1, len(a))
    w = [bobot[k] for k in kk]
    return wakil[kk[min(range(n), key=lambda i: sum(w[j] * D[i][j] for j in range(n)))]]
if __name__ == '__main__':
    import json, time
    sys.path.insert(0, 'kemas'); import lit_es
    from skor_resmi import wer
    FOLDREF = {F: {l.split('\t')[0]: l.rstrip('\n').split('\t', 1)[1] for l in open(f'data/fold/eval_{F}.tsv', encoding='utf-8')} for F in ('A', 'B')}
    SEMUA = dict(FOLDREF['A']); SEMUA.update(FOLDREF['B'])
    NW = {F: sum(len(normalize_text(v).split()) for v in FOLDREF[F].values()) for F in ('A', 'B')}
    KAND = json.load(open('data/fold/kandidat_mentah.json')); T = {}
    for k, l in KAND.items():
        for c in l:
            for nm in c['nama'].split('+'): T[(k, nm)] = c['teks']
    def baca(p):
        d = {}
        try: f = open(p, encoding='utf-8')
        except FileNotFoundError: return d
        for l in f:
            x = l.rstrip('\n').split('\t')
            if len(x) >= 2: d.setdefault(x[0], {})[int(x[1])] = (x[2] if len(x) > 2 else '').split('<asr_text>')[-1].strip()
        return {k: [v[r] for r in sorted(v)] for k, v in d.items()}
    NBF = {}; [NBF.update(baca(f'data/nbest/nbest_{F}.tsv')) for F in ('A', 'B')]
    NBR = baca('data/nbest/nbest_r2_semua.tsv')
    SIS = ['r2ft', 'r2', 'r1', 'ZSnone', 'ZSes', 'r2ft_t0.90', 'r2ft_t0.95', 'r2ft_t1.05', 'r2ft_t1.10', 'r2_t0.90', 'r2_t0.95', 'r2_t1.05', 'r2_t1.10', 'ens_v1', 'ens_v2', 'wh_lv3_auto', 'wh_lv3_en', 'wh_lv3_es', 'wh_turbo_auto']
    kolam = lambda k: [T[(k, s)] for s in SIS if (k, s) in T] + NBF.get(k, []) + NBR.get(k, [])
    gab = lambda a, b: (a * NW['A'] + b * NW['B']) / (NW['A'] + NW['B'])
    for nama, fn in (('lit_es (dikirim)', lit_es.mbr_pilih_1), ('mbr_cepat', mbr_cepat)):
        t0 = time.time(); h = {k: fn([lit_es.pasca(x) for x in kolam(k) if x]) for k in SEMUA}
        a = wer(FOLDREF['A'], {k: h[k] for k in FOLDREF['A']}); b = wer(FOLDREF['B'], {k: h[k] for k in FOLDREF['B']})
        print(f'{nama:18s} A {a:.4f} B {b:.4f} gabung {gab(a,b):.4f}  ({time.time()-t0:.1f} dtk)', flush=True)
