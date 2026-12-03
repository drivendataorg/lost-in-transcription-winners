#!/usr/bin/env python3
"""Tuas $0 dari titipan jv-id (18 Sep): Whisper sebagai KELUARGA BERBOBOT TETAP di ROVER kata,
BUKAN satu kandidat di kolam MBR (di kita: -0,14 poin, suaranya tenggelam 1/27).

Lengan: 155 klip devset es-en, semua anggota BERSIH (tak pernah melihat dev):
  keluarga QWEN   : r2_none, r2_en, r2_t{0.90,0.95,1.05,1.10}, r1_none, base_{none,es,en}
  keluarga WHISPER: turbo_auto, lv3_auto, lv3_en, lv3_es
r2ft SENGAJA TIDAK DIPAKAI (hafal dev: 0,063-0,090 di semua pita durasi) — ia hanya untuk dikirim.

ATURAN KEPUTUSAN (ditulis SEBELUM dijalankan; meniru 91_rover_zs_umum.py jv):
  kandidat = titik kisi P_W terbaik di dev penuh.  LOLOS bila SEMUA:
    (1) perbaikan dev penuh >= 0,35 poin vs P_W=0
    (2) LOSO per penutur (2 lipatan A/B): bobot dipilih di satu lipatan, dinilai di lipatan lain —
        KEDUA lipatan membaik (delta < 0)
    (3) rerata LOSO <= -0,35 poin
  Gagal -> tuas ditutup dan dicatat. "Kisi terbaik" tidak pernah diklaim sebagai hasil.

Pakai: python3 harness/rover_keluarga.py [--p-w 0,0.05,0.10,0.15,0.20] [--margin 0] [--t-ins 0.5]
"""
import argparse
import collections
import re
import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AKAR / "harness"))
sys.path.insert(0, str(AKAR / "kemas"))
import lit_es                                              # noqa: E402
from mbr_cepat import mbr_cepat                            # noqa: E402
from skor_resmi import normalize_text, wer                  # noqa: E402

DIR_QWEN = AKAR / "jobs/eval_es/out_20260905T083745"
DIR_WH = AKAR / "jobs/whisper_es/out_20260911T214154"
QWEN = ["hyp_r2_none.tsv", "hyp_r2_en.tsv", "hyp_r2_t0.90.tsv", "hyp_r2_t0.95.tsv",
        "hyp_r2_t1.05.tsv", "hyp_r2_t1.10.tsv", "hyp_r1_none.tsv",
        "hyp_base_none.tsv", "hyp_base_es.tsv", "hyp_base_en.tsv"]
WHISPER = ["hyp_turbo_auto.tsv", "hyp_lv3_auto.tsv", "hyp_lv3_en.tsv", "hyp_lv3_es.tsv"]


def kunci(x):
    return re.sub(r"\.wav$", "", x.strip())


def kata(t):
    return normalize_text(lit_es.pasca(t or "")).split()


def baca_ref():
    R, F = {}, {}
    for fold in ("A", "B"):
        for baris in open(AKAR / f"data/fold/eval_{fold}.tsv", encoding="utf-8"):
            p = baris.rstrip("\n").split("\t")
            if len(p) >= 2 and p[0]:
                i = kunci(p[0]); R[i] = p[1]; F[i] = fold
    return R, F


def baca_hyp(berkas):
    d = {}
    for baris in open(berkas, encoding="utf-8"):
        p = baris.rstrip("\n").split("\t")
        if len(p) >= 2 and p[0]:
            d[kunci(p[0])] = p[1]
    return d


def lev(a, b):
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def sejajar(a, b):
    """backtrace Levenshtein -> [(i_poros, tok) | (i_poros, None)=hapus | (None, tok, i)=sisipan] (algoritma jv)"""
    n, m = len(a), len(b)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        D[i][0] = i
    for j in range(m + 1):
        D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    i, j, out = n, m, []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i][j] == D[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            out.append((i - 1, b[j - 1])); i -= 1; j -= 1
        elif j > 0 and D[i][j] == D[i][j - 1] + 1:
            out.append((None, b[j - 1], i)); j -= 1
        else:
            out.append((i - 1, None)); i -= 1
    return out[::-1]


def rover(pool, wt, margin, t_ins):
    """poros = anggota berjarak-Levenshtein-berbobot terkecil (MBR); tiap slot: suara terbanyak
    menggantikan poros bila melebihi suara poros + margin; sisipan dipakai bila >= t_ins + margin."""
    n = len(pool)
    W = sum(wt)
    best = min(range(n), key=lambda a: sum(wt[b] * lev(pool[a], pool[b]) for b in range(n) if b != a))
    piv = pool[best]
    vs = [collections.Counter() for _ in piv]
    vi = [collections.Counter() for _ in range(len(piv) + 1)]
    for c, w in zip(pool, wt):
        ss = [None] * len(piv)
        si = [None] * (len(piv) + 1)
        for e in sejajar(piv, c):
            if e[0] is not None:
                ss[e[0]] = e[1]
            elif len(e) == 3:
                k = min(e[2], len(piv))
                si[k] = e[1] if si[k] is None else si[k] + " " + e[1]
        for k, o in enumerate(ss):
            vs[k][o] += w / W
        for k, o in enumerate(si):
            if o:
                vi[k][o] += w / W
    out = []
    for k in range(len(piv) + 1):
        if vi[k]:
            o, v = vi[k].most_common(1)[0]
            if v >= t_ins + margin:
                out.extend(o.split())
        if k < len(piv):
            o, v = vs[k].most_common(1)[0]
            pick = o if (o != piv[k] and v > vs[k][piv[k]] + margin) else piv[k]
            if pick is not None:
                out.append(pick)
    return out


def rakit(R, Q, W_, p_w, margin, t_ins):
    """p_w = bobot TOTAL keluarga Whisper; keluarga Qwen = 1 - p_w, dibagi rata antar anggota."""
    nq, nw = len(Q), len(W_) if W_ else 0
    keluar = {}
    for i in R:
        pool, wt = [], []
        for s in Q:
            if i in s[1]:
                pool.append(kata(s[1][i])); wt.append((1.0 - p_w) / nq)
        if p_w > 0:
            for s in W_:
                if i in s[1]:
                    pool.append(kata(s[1][i])); wt.append(p_w / nw)
        pool = [p for p in pool if p]
        if not pool:
            keluar[i] = ""
        elif len(pool) == 1:
            keluar[i] = " ".join(pool[0])
        else:
            keluar[i] = " ".join(rover(pool, wt, margin, t_ins))
    return keluar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p-w", default="0,0.05,0.10,0.15,0.20")
    ap.add_argument("--margin", type=float, default=0.0)
    ap.add_argument("--t-ins", type=float, default=0.5)
    ap.add_argument("--kontrol-duplikat", type=int, default=0,
                    help="tambah N anggota DUPLIKAT dari hip Qwen pertama ke slot keluarga kedua "
                         "(kontrol: apakah untung berasal dari KERAGAMAN keluarga, atau sekadar jumlah anggota?)")
    a = ap.parse_args()
    KISI = [float(x) for x in a.p_w.split(",")]

    R, F = baca_ref()
    Q = [(b, baca_hyp(DIR_QWEN / b)) for b in QWEN]
    W_ = [(b, baca_hyp(DIR_WH / b)) for b in WHISPER]
    if a.kontrol_duplikat:
        W_ = [(f"duplikat{i+1}_dari_{Q[0][0]}", Q[0][1]) for i in range(a.kontrol_duplikat)]
        print(f"KONTROL DUPLIKAT: {len(W_)} anggota isinya hip Qwen yang sama persis "
              f"(bukan Whisper) -> untung yang tersisa = efek JUMLAH anggota, bukan keragaman keluarga")
    kurang = [(n, len(R) - len(h)) for n, h in Q + W_ if len(h) < len(R)]
    if kurang:
        print(f"PERINGATAN anggota tanpa hip lengkap (nama, kurang): {kurang}", file=sys.stderr)
    print(f"lengan bersih: {len(R)} klip (A={sum(1 for f in F.values() if f=='A')} · "
          f"B={sum(1 for f in F.values() if f=='B')}) · keluarga Qwen {len(Q)} anggota · Whisper {len(W_)} anggota")
    print(f"margin={a.margin} t_ins={a.t_ins}; r2ft tidak dipakai (hafal dev)\n")

    mbr = {i: mbr_cepat([lit_es.pasca(s[1][i]) for s in Q if i in s[1] and s[1][i]]) for i in R}
    print(f'referensi MBR keluarga Qwen (yang kita pakai selama ini): {wer(R, mbr)*100:.2f}')

    print(f'\n{"P_W":>6s} {"dev penuh":>10s} {"delta":>8s} {"lipatan A":>10s} {"lipatan B":>10s}')
    hasil = {}
    for p_w in KISI:
        H = rakit(R, Q, W_, p_w, a.margin, a.t_ins)
        w_all = wer(R, H) * 100
        wA = wer({i: R[i] for i in R if F[i] == "A"}, H) * 100
        wB = wer({i: R[i] for i in R if F[i] == "B"}, H) * 100
        hasil[p_w] = (w_all, wA, wB)
        d = "" if p_w == 0 else f"{w_all - hasil[0.0][0]:+.2f}"
        print(f"{p_w:6.2f} {w_all:10.2f} {d:>8s} {wA:10.2f} {wB:10.2f}")

    dasar = hasil[0.0]
    kandidat = min((k for k in KISI if k > 0), key=lambda k: hasil[k][0]) if len(KISI) > 1 else None
    print("\n-- gerbang (aturan ditulis di docstring, SEBELUM dijalankan) --")
    if kandidat is None:
        print("  hanya P_W=0 yang diuji -> tak ada kandidat tuas")
        return 0
    gain = dasar[0] - hasil[kandidat][0]
    lolos1 = gain >= 0.35
    loso = []
    for latih, uji in (("A", "B"), ("B", "A")):
        i_latih, i_uji = (1, 2) if latih == "A" else (2, 1)
        pilih = min((k for k in KISI if k > 0), key=lambda k: hasil[k][i_latih])
        loso.append((latih, pilih, hasil[pilih][i_uji] - dasar[i_uji]))
    lolos2 = all(d < 0 for _, _, d in loso)
    rerata = sum(d for _, _, d in loso) / len(loso)
    lolos3 = rerata <= -0.35
    print(f"  kandidat = P_W {kandidat} (terbaik di dev penuh)")
    print(f"  (1) perbaikan dev penuh {gain:+.2f} poin (butuh >= +0.35)   -> {'LULUS' if lolos1 else 'GAGAL'}")
    for latih, pilih, d in loso:
        print(f"  (2) LOSO: bobot dipilih di lipatan {latih} (P_W {pilih}) -> dinilai di lipatan lain: {d:+.2f} poin")
    print(f"  (2) kedua lipatan membaik                                  -> {'LULUS' if lolos2 else 'GAGAL'}")
    print(f"  (3) rerata LOSO {rerata:+.2f} poin (butuh <= -0.35)        -> {'LULUS' if lolos3 else 'GAGAL'}")
    print(f"\n  VONIS: {'LOLOS — layak dikirim sebagai probe papan' if (lolos1 and lolos2 and lolos3) else 'GAGAL — tuas ditutup, dicatat di jurnal'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
