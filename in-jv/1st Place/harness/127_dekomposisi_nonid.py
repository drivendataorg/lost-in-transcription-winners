#!/usr/bin/env python3
# audit_py: izinkan rakitan
# audit_py: izinkan T
"""127_dekomposisi_nonid.py — MENGAPA gain non-id era Qwen tak terbawa, era Omni terbawa? (27 Sep 2026, user: "telusuri penyebabnya cari pola")
Memecah galat kata non-id (jv/unk/both) tiap paket menjadi: VARIAN (substitusi yg hanya beda ejaan/konvensi: gak↔nggak, kui↔kuwi, opo↔apa, dh/th, é, …),
SUB-LAIN (salah dengar sungguhan), HILANG (kata ref tak ada), dan SISIPAN (kata hyp tanpa pasangan, tak berlabel). Penggaris = normalize_text resmi + jejak Levenshtein 109.
Pakai: 127_dekomposisi_nonid.py nama=berkas [nama=berkas ...]  (jsonl {id,hyp} atau tsv id<TAB>teks); cetak tabel + Δ antar berkas berurutan."""
import json, sys, os, re, unicodedata
ARGS = sys.argv[1:]
sys.argv = ['x']; exec(open(os.path.join(os.environ['LIT_DATA'], 'lomba-transkripsi/v2/analisis/97_wasit_lipat.py')).read().split("if __name__")[0])
TAG = {}
for l in open(REPO / 'v2/jobs/latih/tag_dev.tsv', encoding='utf-8'):
    f, t = l.rstrip('\n').split('\t', 1); TAG[f.rsplit('.', 1)[0]] = [x.rsplit('/', 1) for x in t.split()]
DEV = {json.loads(l)['id']: json.loads(l) for l in open(REPO / 'v2/data/dev_all.jsonl', encoding='utf-8')}
# kelas varian: pasangan konvensi yg sering (BEDAH-DEV §C/§D) + aturan fonologis/ortografis
PASANGAN = [{'gak','nggak','enggak','ngga','ga','nggak...'},{'kayak','kaya','kek','koyo'},{"'kan",'kan'},{'pengen','pengin','kepengen'},{'kui','kuwi'},{'loh','lho'},{'yo','ya','iya'},{'ki','iki'},{'opo','apa'},
            {'ono','ana'},{'iso','isa','bisa'},{'tahu','tau'},{'wes','wis','uwis'},{'jadi','dadi'},{'soalnya','soale'},{'ning','neng'},{'tuh','itu'},{'tahun','taun'},{'kalo','kalau'},{'tetap','tetep'},
            {'temenku','temanku'},{'temen','teman'},{'mergo','merga'},{'sampai','sampek','sampe'},{'senang','seneng'},{'pake','pakai'},{'rodo','rada'},{'dewe','dhewe'},{'duwe','nduwe'},{'nggo','nganggo'},
            {'karna','karena'},{'udah','sudah','wes'},{'emang','memang'},{'enggak...','gak...','nggak...'},{'sebenernya','sebenarnya'},{'yaudah','udah'},{'gitulah','lah'},{'mboh','mbuh'},{'entok','entuk'}]
K = {}
for s in PASANGAN:
    for w in s: K[w] = s
def kanon(w):
    w = unicodedata.normalize('NFD', w); w = ''.join(c for c in w if unicodedata.category(c) != 'Mn'); w = w.lower().replace("'", '')
    w = re.sub(r'\.\.\.$', '', w); w = w.replace('dh', 'd').replace('th', 't'); w = re.sub(r'(.)\1+', r'\1', w); return w
def varian(r, h):
    if h is None or r == h: return False
    if r.lower() in K and h.lower() in K[r.lower()]: return True
    kr, kh = kanon(r), kanon(h)
    if kr == kh: return True
    # akhiran -e/-é vs -nya, o/a di akhir (opo/apa), 1 huruf beda pada kata ≥4 huruf
    if len(kr) >= 4 and len(kh) >= 4 and (kr[:-1] == kh[:-1]) and {kr[-1], kh[-1]} <= set('aoeiu'): return True
    if len(kr) >= 5 and len(kr) == len(kh) and sum(a != b for a, b in zip(kr, kh)) == 1: return True
    return False
def jejak(a, b):   # a=hyp b=ref → daftar (j_ref, token_hyp|None) + jumlah sisipan
    n, m = len(a), len(b); D = [[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1): D[i][0] = i
    for j in range(m+1): D[0][j] = j
    for i in range(1, n+1):
        for j in range(1, m+1): D[i][j] = min(D[i-1][j]+1, D[i][j-1]+1, D[i-1][j-1]+(a[i-1] != b[j-1]))
    i, j, out, ins = n, m, [], 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i][j] == D[i-1][j-1] + (a[i-1] != b[j-1]): out.append((j-1, a[i-1])); i -= 1; j -= 1
        elif j > 0 and D[i][j] == D[i][j-1] + 1: out.append((j-1, None)); j -= 1
        else: ins += 1; i -= 1
    return out, ins
def baca(p):
    H = {}
    for l in open(p, encoding='utf-8'):
        if not l.strip(): continue
        if p.endswith('.tsv'): k, _, t = l.rstrip('\n').partition('\t'); k = k.rsplit('/', 1)[-1].rsplit('.', 1)[0]
        else: d = json.loads(l); k = d['id']; t = d.get('hyp', d.get('text', '')); t = ' '.join(t) if isinstance(t, list) else t
        H[k] = t
    return H
HASIL = {}
for a in ARGS:
    nama, p = a.split('=', 1); H = baca(p); c = dict(varian=0, sublain=0, hilang=0, benar=0, sisip=0, n_nonid=0, n=0, id_salah=0)
    for i in DEV:
        if i not in H: continue
        ref = T.normalize_text(DEV[i]['ref']).split(); hyp = T.normalize_text(H[i]).split()
        tg = TAG.get(i, []); lab = [t for _, t in tg] if len(tg) == len(ref) else [{w.lower(): t for w, t in tg}.get(w.lower(), 'unk') for w in ref]
        al, ins = jejak(hyp, ref); c['sisip'] += ins; c['n'] += len(ref)
        for j, h in al:
            if lab[j] == 'id':
                c['id_salah'] += (h != ref[j]); continue
            c['n_nonid'] += 1
            if h == ref[j]: c['benar'] += 1
            elif h is None: c['hilang'] += 1
            elif varian(ref[j], h): c['varian'] += 1
            else: c['sublain'] += 1
    HASIL[nama] = c
    N = c['n']; print(f"{nama:8s} kata {N:5d} · non-id {c['n_nonid']:5d}: varian {100*c['varian']/N:5.2f} · sub-lain {100*c['sublain']/N:5.2f} · hilang {100*c['hilang']/N:5.2f} | id salah {100*c['id_salah']/N:5.2f} | sisipan {100*c['sisip']/N:5.2f}  (poin WER penuh)")
nm = list(HASIL)
print('\nΔ berurutan (poin WER penuh; negatif = membaik):')
for a, b in zip(nm, nm[1:]):
    A, B = HASIL[a], HASIL[b]; N = A['n']
    print(f"  {a:8s}→{b:8s}: varian {100*(B['varian']-A['varian'])/N:+.2f} · sub-lain {100*(B['sublain']-A['sublain'])/N:+.2f} · hilang {100*(B['hilang']-A['hilang'])/N:+.2f} | id {100*(B['id_salah']-A['id_salah'])/N:+.2f} | sisipan {100*(B['sisip']-A['sisip'])/N:+.2f}")
