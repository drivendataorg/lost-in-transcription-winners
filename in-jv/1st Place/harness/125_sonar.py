#!/usr/bin/env python3
# audit_py: izinkan rakitan
# audit_py: izinkan T
"""125_sonar.py — SONAR PAPAN (26 Sep 2026, user: "12 submisi seharusnya sudah seperti sonar"; pra-registrasi RENCANA-V2 23:5x).
Menilai transkrip per klip dari BERBAGAI generasi (tsv id<TAB>teks, jsonl {id, hyp: list|str}) dengan PENGGARIS YANG SAMA PERSIS dgn 109:
normalisasi T.normalize_text (97), label bahasa kata rujukan tag_dev.tsv (jv/id/both/unk), jejak Levenshtein `hits` 109.
Keluaran per berkas: WER penuh, non-id (jv+unk+both), per tag, per penutur, per fold (C2/C5), laju S/D/I, klip ≥25 dtk vs <25 dtk, cakupan klip.
Klip yang tak ada di berkas → DILAPORKAN (cakupan), tidak dianggap kosong diam-diam. Pakai: 125_sonar.py nama=berkas [nama=berkas ...] > tabel.tsv"""
import collections, json, os, sys
ARGS = sys.argv[1:]
sys.argv = ['x']; exec(open(os.path.join(os.environ['LIT_DATA'], 'lomba-transkripsi/v2/analisis/97_wasit_lipat.py')).read().split("if __name__")[0])
TAG = {}
for l in open(REPO / 'v2/jobs/latih/tag_dev.tsv', encoding='utf-8'):
    f, t = l.rstrip('\n').split('\t', 1); TAG[f.rsplit('.', 1)[0]] = [x.rsplit('/', 1) for x in t.split()]
def jejak(a, b):   # a = hyp, b = ref → (indeks ref yang cocok, S, D, I) — pola `hits` 109 + hitung jenis
    n, m = len(a), len(b); D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): D[i][0] = i
    for j in range(m + 1): D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1): D[i][j] = min(D[i-1][j] + 1, D[i][j-1] + 1, D[i-1][j-1] + (a[i-1] != b[j-1]))
    i, j, h, S, De, I = n, m, set(), 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i][j] == D[i-1][j-1] + (a[i-1] != b[j-1]):
            if a[i-1] == b[j-1]: h.add(j - 1)
            else: S += 1
            i -= 1; j -= 1
        elif j > 0 and D[i][j] == D[i][j-1] + 1: De += 1; j -= 1
        else: I += 1; i -= 1
    return h, S, De, I
DEV = {json.loads(l)['id']: json.loads(l) for l in open(REPO / 'v2/data/dev_all.jsonl', encoding='utf-8')}
FOLD = {}
for C in ('2', '5'):
    for l in open(REPO / f'v2/data/dev_lipat_hanya{C}.jsonl', encoding='utf-8'): FOLD[json.loads(l)['id']] = 'C' + C
def baca(p):
    H = {}
    for l in open(p, encoding='utf-8'):
        if not l.strip(): continue
        if p.endswith('.tsv'):
            k, _, t = l.rstrip('\n').partition('\t'); k = k.rsplit('/', 1)[-1].rsplit('.', 1)[0]
        else:
            d = json.loads(l); k = d['id']; t = d.get('hyp', d.get('text', ''))
            t = ' '.join(t) if isinstance(t, list) else t
        H[k] = t
    return H
KOL = ['nama', 'cakupan', 'penuh', 'nonid', 'id', 'jv', 'both', 'unk', 'S', 'D', 'I', 'spk1', 'spk5', 'spk6', 'spk7', 'C2', 'C5', 'panjang', 'pendek']
print('\t'.join(KOL))
for a in ARGS:
    nama, p = a.split('=', 1); H = baca(p)
    ada = [i for i in DEV if i in H and (not os.environ.get('HANYA_FOLD') or FOLD.get(i) == os.environ['HANYA_FOLD'])]
    hilang = sum(1 for i in DEV if i not in H and (not os.environ.get('HANYA_FOLD') or FOLD.get(i) == os.environ['HANYA_FOLD']))
    E = collections.Counter(); N = collections.Counter(); S = De = I = 0
    for i in ada:
        ref = T.normalize_text(DEV[i]['ref']).split(); hyp = T.normalize_text(H[i]).split()
        tg = TAG.get(i, []); lab = [t for _, t in tg] if len(tg) == len(ref) else [{w.lower(): t for w, t in tg}.get(w.lower(), 'unk') for w in ref]
        h, s, d, ins = jejak(hyp, ref); e = s + d + ins; S += s; De += d; I += ins
        kel = ['penuh', 'spk' + str(DEV[i]['speaker']), FOLD.get(i, '?'), 'panjang' if DEV[i]['duration'] >= 25000 else 'pendek']
        for k in kel: E[k] += e; N[k] += len(ref)
        for j, t in enumerate(lab):
            N[t] += 1; E[t] += (j not in h)
            if t in ('jv', 'unk', 'both'): N['nonid'] += 1; E['nonid'] += (j not in h)
    r = lambda k: f"{100 * E[k] / N[k]:.3f}" if N[k] else 'NA'
    print('\t'.join([nama, f"{len(ada)}/{len(DEV)}", r('penuh'), r('nonid'), r('id'), r('jv'), r('both'), r('unk'),
                     f"{100*S/N['penuh']:.3f}", f"{100*De/N['penuh']:.3f}", f"{100*I/N['penuh']:.3f}",
                     r('spk1'), r('spk5'), r('spk6'), r('spk7'), r('C2'), r('C5'), r('panjang'), r('pendek')]))
    if hilang: print(f'# {nama}: {hilang} klip TIDAK ADA di berkas (cakupan parsial — bandingkan hanya dgn cakupan sama)', file=sys.stderr)
