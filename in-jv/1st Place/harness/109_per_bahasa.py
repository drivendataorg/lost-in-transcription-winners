#!/usr/bin/env python3
# audit_py: izinkan rakitan
# audit_py: izinkan T
# audit_py: izinkan gabung
"""109_per_bahasa.py — APAKAH KITA SELAMA INI MENILAI DENGAN CAMPURAN BAHASA YANG SALAH? (23 Sep 2026, pertanyaan user
"kenapa sangat sulit mendapatkan 0,21, curiga ada yang terlewat").

Fakta yang terukur sejak 28 Agu (log eksekusi id-153) tapi TAK PERNAH dipakai dalam keputusan: tes "beberapa kali lebih Jawa"
daripada dev (kepadatan kata fungsi Jawa jauh lebih tinggi). Semua gerbang kita memakai WER dev yang dominan Indonesia.
Maka tuas yang MEMPERBAIKI kata Jawa tetapi sedikit merusak kata Indonesia akan tampak GAGAL di dev, padahal bisa MENANG di papan.
Skrip ini, untuk tiap varian inti (dump Omni per fold; Qwen fold v13 sama untuk semua), menghitung laju salah per label bahasa kata
rujukan (tag_dev.tsv: jv / id / both / unk; jejak Levenshtein, sama dgn 103_minoritas), lalu memproyeksikan ke campuran yang
bobot kata Jawanya dikali k (k=1 = dev apa adanya; k=2, 3, 4 = sensitivitas, karena angka persis tes sudah diredaksi).
Proksi: laju salah per kata rujukan (sisipan tak berlabel bahasa → tak masuk proksi; dilaporkan juga WER penuh).
Pakai: 109_per_bahasa.py <konfig.json> <nama_varian> <pola_omni dgn {C}>   (pola kosong "-" = v13 dari konfig)"""
import collections, json, os, sys, itertools
kp, NAMA, POLA = sys.argv[1], sys.argv[2], sys.argv[3]
sys.argv = ['x']; exec(open(os.path.join(os.environ['LIT_DATA'], 'lomba-transkripsi/v2/analisis/97_wasit_lipat.py')).read().split("if __name__")[0])
TAG = {}
for l in open(REPO / 'v2/jobs/latih/tag_dev.tsv', encoding='utf-8'):
    f, t = l.rstrip('\n').split('\t', 1); TAG[f.rsplit('.', 1)[0]] = [x.rsplit('/', 1) for x in t.split()]
def hits(a, b):
    n, m = len(a), len(b); D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): D[i][0] = i
    for j in range(m + 1): D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1): D[i][j] = min(D[i-1][j] + 1, D[i][j-1] + 1, D[i-1][j-1] + (a[i-1] != b[j-1]))
    i, j, h = n, m, set()
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i][j] == D[i-1][j-1] + (a[i-1] != b[j-1]):
            if a[i-1] == b[j-1]: h.add(j - 1)
            i -= 1; j -= 1
        elif j > 0 and D[i][j] == D[i][j-1] + 1: j -= 1
        else: i -= 1
    return h
PQ = float(os.environ.get('PQ', '0.31'))   # 25 Sep: sapuan porsi suara Qwen (bawaan v13 0,31)
K = json.load(open(kp, encoding='utf-8')); ns = rakitan(0, [], PQ)
NREF = collections.Counter(); SALAH = collections.Counter(); E = N = 0; KLIP = {}
HYP = open(os.environ['HYP_OUT'], 'w', encoding='utf-8') if os.environ.get('HYP_OUT') else None
for C, L in K['lipat'].items():
    path = L['omni'] if POLA == '-' else POLA.format(C=C)
    OM = {}
    for l in open(path, encoding='utf-8'):
        d = json.loads(l); OM[d['id']] = [[g] + [s[u] for s in d.get('u_s', [])] for u, g in enumerate(d['u_g'])]
    _QF = [f for f in L['qwen'] if os.environ.get('QWEN_ONLY', '').format(C=C) in ('', os.path.basename(f))]   # 25 Sep: QWEN_ONLY=<basename> → satu model Qwen (uji zip kecil)
    assert _QF, 'QWEN_ONLY tak cocok'
    QS = [{json.loads(l)['id']: json.loads(l)['u'] for l in open(f, encoding='utf-8')} for f in _QF]
    for l in itertools.islice(open(L['held'], encoding='utf-8'), int(os.environ.get('LIMIT', '0')) or None):
        r = json.loads(l); i = r['id']; nu = len(OM[i])
        uq = [[(QS[m].get(i, [])[u] if u < len(QS[m].get(i, [])) else '') for m in range(len(QS))] for u in range(nu)]
        pkg = T.normalize_text(gabung(ns, OM[i], uq, [''] * nu, [[] for _ in range(nu)])).split(); ref = T.normalize_text(r['ref']).split()
        tg = TAG.get(i, []); lab = [t for _, t in tg] if len(tg) == len(ref) else [{w.lower(): t for w, t in tg}.get(w.lower(), 'unk') for w in ref]
        h = hits(pkg, ref); E += ns['lev'](pkg, ref); N += len(ref)
        for j, t in enumerate(lab): NREF[t] += 1; SALAH[t] += (j not in h)
        if HYP: HYP.write(json.dumps({'id': i, 'lipat': C, 'ref': ref, 'hyp': pkg, 'tag': lab}, ensure_ascii=False) + '\n')   # 26 Sep: bedah galat (HYP_OUT)
        KLIP[i] = [sum(1 for j, t in enumerate(lab) if t in ('jv', 'unk', 'both') and j not in h), sum(1 for t in lab if t in ('jv', 'unk', 'both'))]   # 25 Sep: per klip utk bootstrap gerbang kirim
out = {'varian': NAMA, 'wer_penuh': E / max(N, 1), 'per_tag': {t: {'n': NREF[t], 'salah': SALAH[t], 'laju': SALAH[t] / max(NREF[t], 1)} for t in NREF}}
out['klip_nonid'] = KLIP
print('HASIL_JSON', json.dumps(out))
NI = [t for t in ('jv', 'unk', 'both') if t in out['per_tag']]; out['nonid'] = sum(out['per_tag'][t]['salah'] for t in NI) / max(sum(out['per_tag'][t]['n'] for t in NI), 1)
print(f"NONID {NAMA} PQ={PQ}: {out['nonid']:.5f} (n={sum(out['per_tag'][t]['n'] for t in NI)})")
print(f"{NAMA}: WER penuh {out['wer_penuh']:.5f} · " + ' · '.join(f"{t} {v['laju']:.4f} (n={v['n']})" for t, v in sorted(out['per_tag'].items())))
print('VONIS PER-BAHASA: selesai')
