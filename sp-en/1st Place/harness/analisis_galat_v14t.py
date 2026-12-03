#!/usr/bin/env python3
"""ANALISIS GALAT v14t (30 Sep, perintah user "ok gas") — di mana sisa galat dev155 berada. HANYA STATISTIK ke stdout (aturan: tanpa teks rujukan/hyp).
(berkas terpisah dari analisis_galat.py lama 5 Sep) Dipanggil dari harness/ganti_whisperft.py (env ANALISIS=<leksikon.tsv>, dasar v14t) dgn R (ref), H (hyp v14t), D (durasi), F (lipatan), anggota {nama: {id: hyp}}.
Tokenisasi = skor resmi (skor_resmi.tok, peka huruf). Kategori tiap operasi penjajaran (Levenshtein + jejak balik):
  S: huruf-saja (sama bila kecil) · aksen-saja · tanda '/- saja · angka · pengisi (daftar tetap) · pecah/gabung (dua token = satu token) · kata lain
  D/I: pengisi · kata lain. Bahasa token (leksikon Bangor: n_eng/n_spa; ambigu bila minoritas >20 %).
Batas oracle: per klip galat terkecil di antara {v14t + anggota} ⇒ ruang maksimum pemilihan per klip (bukan target; batas atas)."""
import collections, unicodedata
from skor_resmi import tok, edit

PENGISI = {'uh', 'um', 'eh', 'mm', 'hmm', 'ah', 'oh', 'mhm', 'uhhuh', 'uh-huh', 'huh', 'ay', 'em', 'er', 'hm', 'mm-hmm', 'mhmm', 'ajá', 'aha', 'uh-oh', 'eh-eh'}
tanpa_aksen = lambda s: ''.join(c for c in unicodedata.normalize('NFD', s) if unicodedata.category(c) != 'Mn')

def _biaya(a, b):   # substitusi: 1, dikurangi sedikit bila mirip (huruf/aksen/tanda saja) ⇒ jejak seri memilih pasangan yang mirip; JUMLAH operasi tetap minimal
    if a == b: return 0.0
    x, y = tanpa_aksen(a.lower()).replace("'", '').replace('-', ''), tanpa_aksen(b.lower()).replace("'", '').replace('-', '')
    return 0.999 if x == y else 1.0

def jajar(r, h):
    n, m = len(r), len(h); d = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): d[i][0] = float(i)
    for j in range(m + 1): d[0][j] = float(j)
    for i in range(1, n + 1):
        for j in range(1, m + 1): d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + _biaya(r[i - 1], h[j - 1]))
    ops = []; i, j = n, m; eq = lambda x, y: abs(x - y) < 1e-9
    while i or j:
        if i and j and eq(d[i][j], d[i - 1][j - 1] + _biaya(r[i - 1], h[j - 1])): ops.append(('C' if r[i - 1] == h[j - 1] else 'S', r[i - 1], h[j - 1])); i -= 1; j -= 1
        elif i and eq(d[i][j], d[i - 1][j] + 1): ops.append(('D', r[i - 1], None)); i -= 1
        else: ops.append(('I', None, h[j - 1])); j -= 1
    return ops[::-1]

def jalan(R, H, D, F, anggota, lex_path):
    lex = {}
    for l in open(lex_path, encoding='utf-8'):
        k, a, b = l.rstrip('\n').split('\t'); lex[k] = (int(a), int(b))
    def bhs(t):
        k = t.lower().strip("'"); a, b = lex.get(k, (0, 0))
        if a + b == 0: return 'takdikenal'
        return 'ambigu' if min(a, b) > 0.2 * (a + b) else ('eng' if a > b else 'spa')
    kat = collections.Counter(); op = collections.Counter(); bref = collections.Counter(); bsal = collections.Counter(); bins = collections.Counter()
    per = {}; nref = 0
    for i in R:
        r, h = tok(R[i]), tok(H.get(i, '')); ops = jajar(r, h); nref += len(r); e = 0
        for t in r: bref[bhs(t)] += 1
        k = 0
        while k < len(ops):
            o, a, b = ops[k]
            if o == 'C': k += 1; continue
            e += 1; op[o] += 1
            nx = ops[k + 1] if k + 1 < len(ops) else None
            if o == 'S':
                bsal[bhs(a)] += 1
                if nx and nx[0] == 'I' and a.lower().replace('-', '') == (b + nx[2]).lower().replace('-', ''): kat['S pecah (1 ref → 2 hyp)'] += 1
                elif nx and nx[0] == 'D' and b.lower().replace('-', '') == (a + nx[1]).lower().replace('-', ''): kat['S gabung (2 ref → 1 hyp)'] += 1
                elif a.lower() == b.lower(): kat['S huruf besar/kecil saja'] += 1
                elif tanpa_aksen(a.lower()) == tanpa_aksen(b.lower()): kat['S aksen saja'] += 1
                elif a.lower().replace("'", '').replace('-', '') == b.lower().replace("'", '').replace('-', ''): kat["S tanda '/- saja"] += 1
                elif any(c.isdigit() for c in a + b): kat['S angka'] += 1
                elif a.lower() in PENGISI or b.lower() in PENGISI: kat['S pengisi'] += 1
                else: kat['S kata lain'] += 1
            elif o == 'D':
                bsal[bhs(a)] += 1; kat['D pengisi' if a.lower() in PENGISI else 'D kata lain'] += 1
            else:
                bins[bhs(b)] += 1; kat['I pengisi' if b.lower() in PENGISI else 'I kata lain'] += 1
            k += 1
        per[i] = (e, len(r))
    E = sum(e for e, _ in per.values()); W = 100 * E / nref
    wl = 100 * sum(edit(tok(R[i], True), tok(H.get(i, ''), True)) for i in R) / nref
    print(f'== ANALISIS GALAT v14t dev155: token ref {nref} · galat {E} · WER {W:.2f} (S {op["S"]} · D {op["D"]} · I {op["I"]}) · WER huruf-kecil {wl:.2f} (selisih {W - wl:.2f} poin = galat huruf)')
    print('-- kategori (jumlah · % galat · poin WER):')
    for k, v in kat.most_common(): print(f'   {k:<28} {v:5d} · {100 * v / E:5.1f}% · {100 * v / nref:.2f}')
    print('-- bahasa token rujukan (S+D per token ref) · sisipan per bahasa token hyp:')
    for b in ('eng', 'spa', 'ambigu', 'takdikenal'):
        print(f'   {b:<11} ref {bref[b]:5d} ({100 * bref[b] / nref:4.1f}%) · S+D {bsal[b]:4d} · laju {100 * bsal[b] / max(1, bref[b]):5.2f}% · sisip {bins[b]:4d} · poin WER {100 * (bsal[b] + bins[b]) / nref:.2f}')
    print('-- pita durasi (klip · token ref · WER · % galat):')
    for lo, hi in ((0, 2), (2, 5), (5, 10), (10, 20), (20, 60), (60, 1e9)):
        ids = [i for i in R if lo <= D[i] < hi]
        if not ids: continue
        e = sum(per[i][0] for i in ids); n = sum(per[i][1] for i in ids)
        print(f'   {lo:>3}–{hi if hi < 1e9 else "∞"} dtk: {len(ids):4d} klip · {n:5d} token · WER {100 * e / max(1, n):6.2f} · {100 * e / E:5.1f}% galat')
    for f in 'AB':
        ids = [i for i in R if F[i] == f]; e = sum(per[i][0] for i in ids); n = sum(per[i][1] for i in ids)
        print(f'-- lipatan {f}: {len(ids)} klip · WER {100 * e / n:.2f} · {100 * e / E:.1f}% galat')
    urut = sorted((e for e, _ in per.values()), reverse=True); nk = len(urut)
    for q in (0.05, 0.10, 0.25):
        k = max(1, round(q * nk)); print(f'-- konsentrasi: {int(q * 100)}% klip terburuk ({k}) memuat {100 * sum(urut[:k]) / E:.1f}% galat')
    print(f'-- klip tanpa galat: {sum(1 for e, _ in per.values() if e == 0)}/{nk}')
    print('-- anggota sendiri & batas oracle per klip:')
    nama = ['v14t'] + list(anggota); HH = {'v14t': H, **anggota}
    ek = {m: {i: edit(tok(R[i]), tok(HH[m].get(i, ''))) for i in R} for m in nama}
    for m in nama: print(f'   {m:<14} WER {100 * sum(ek[m].values()) / nref:6.2f} · klip terbaik-bersama {sum(1 for i in R if ek[m][i] == min(ek[x][i] for x in nama))}/{nk}')
    orc = sum(min(ek[m][i] for m in nama) for i in R)
    print(f'   ORACLE {{v14t+anggota}} WER {100 * orc / nref:.2f} (ruang pemilihan ≤ {W - 100 * orc / nref:.2f} poin) · klip v14t kalah dari anggota terbaik: {sum(1 for i in R if ek["v14t"][i] > min(ek[m][i] for m in nama))}/{nk}')
