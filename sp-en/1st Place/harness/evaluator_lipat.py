#!/usr/bin/env python3
"""EVALUATOR LIPAT (setara paket, tanpa hafalan) — padanan "wasit-lipat" jv (jv RENCANA-V2 19 Sep 16:09).

Kenapa: jv membuktikan (v14, papan id-2077) bahwa anggota zero-shot yang dinilai di atas inti TANPA adaptasi dev
("wasit bersih") memberi −0,58, tetapi di papan +0,10; evaluator yang memakai inti SETARA PAKET yang dilatih tanpa
penutur uji memberi +0,14 (cocok papan). Uji ROVER+Whisper kita 18 Sep (−0,60) dibuat di skala yang gagal itu.

Kolam per klip = kolam v4b (kemas/main.py RENCANA), tetapi r2ft diganti r2ft-LIPAT (dilatih di penutur lain):
  r2ft-lipat: greedy (foldens hyp_F_base) + beam-8 n-best (data/nbest/nbest_F.tsv) + tempo 0,90/0,95/1,05
  r2: greedy + beam-8 n-best (nbest_r2_semua) + tempo x4 · r1 · ZS none · ZS Spanish        = 28 kandidat
Whisper (v5): hanya varian yang AKAN dijalankan paket: lv3_es + lv3_auto.
Rakitan v4b = pasca -> penjaga durasi (<= max(12, 4 kata/dtk)) -> mbr_pilih_1 (fungsi paket yang sama).

GERBANG (ditulis SEBELUM dijalankan, 21 Sep):
  v5 (ROVER keluarga Qwen 0,75 / Whisper 0,25, margin 0, T_INS 0,5) dianggap NYATA hanya bila
  delta(v5 - v4b) <= -2 x (1,32 x SE bootstrap berpasangan)  DAN  kedua penutur membaik.
  (1,32 = koreksi jv: bootstrap meremehkan derau null empiris 32%.)
Keluaran HANYA statistik.
Pakai: python3 harness/evaluator_lipat.py
"""
import pathlib
import random
import subprocess
import sys

AKAR = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AKAR / 'harness'))
sys.path.insert(0, str(AKAR / 'kemas'))
import lit_es                                                        # noqa: E402
from rover_keluarga import baca_hyp, baca_ref, kata, kunci, rover    # noqa: E402
from skor_resmi import wer                                           # noqa: E402

FOLD = AKAR / 'jobs/foldens_es/out_20260911T182618'
QW = AKAR / 'jobs/eval_es/out_20260905T083745'
WH = AKAR / 'jobs/whisper_es/out_20260911T214154'
NB = AKAR / 'data/nbest'
import os
# release: default = the dev clips as unpacked by the training jobs ($LIT_DATA/dev/enspa_dev/clips); was a folder in the VM home
KLIP = pathlib.Path(os.environ.get('LIT_KLIP', os.path.join(os.environ.get('LIT_DATA', '.'), 'dev', 'enspa_dev', 'clips')))
JAGA_AMBANG, JAGA_MIN = 4.0, 12


def baca_nbest(p):
    d = {}
    for baris in open(p, encoding='utf-8'):
        x = baris.rstrip('\n').split('\t')
        if len(x) >= 2:
            t = (x[2] if len(x) > 2 else '').split('<asr_text>')[-1].strip()
            d.setdefault(kunci(x[0]), {})[int(x[1])] = t
    return {k: [v[r] for r in sorted(v)] for k, v in d.items()}


def durasi(ids):
    D = {}
    for i in ids:
        r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0',
                            str(KLIP / f'{i}.mp3')], capture_output=True, text=True, timeout=30)
        D[i] = float(r.stdout.strip())
    return D


def kolam(R, F):
    """{id: {'qwen': [teks...], 'wh': [teks...], 'wh4': [...]}} — teks mentah (belum pasca)."""
    g = {f: baca_hyp(FOLD / f'hyp_{f}_base.tsv') for f in 'AB'}
    t = {(f, s): baca_hyp(FOLD / f'hyp_{f}_{s}.tsv') for f in 'AB' for s in ('0.90', '0.95', '1.05')}
    nb = {f: baca_nbest(NB / f'nbest_{f}.tsv') for f in 'AB'}
    nbr2 = baca_nbest(NB / 'nbest_r2_semua.tsv')
    q = {n: baca_hyp(QW / f'hyp_{n}.tsv') for n in ('r2_none', 'r1_none', 'base_none', 'base_es',
                                                   'r2_t0.90', 'r2_t0.95', 'r2_t1.05', 'r2_t1.10')}
    w = {n: baca_hyp(WH / f'hyp_{n}.tsv') for n in ('lv3_es', 'lv3_auto', 'turbo_auto', 'lv3_en')}
    P = {}
    for i in R:
        f = F[i]
        qq = [g[f][i]] + nb[f][i] + [t[(f, s)][i] for s in ('0.90', '0.95', '1.05')]
        qq += [q['r2_none'][i]] + nbr2[i] + [q[f'r2_t{s}'][i] for s in ('0.90', '0.95', '1.05', '1.10')]
        qq += [q['r1_none'][i], q['base_none'][i], q['base_es'][i]]
        P[i] = {'qwen': qq, 'wh': [w['lv3_es'][i], w['lv3_auto'][i]],
                'wh4': [w[n][i] for n in ('lv3_es', 'lv3_auto', 'turbo_auto', 'lv3_en')]}
    return P


def jaga(ts, dur):
    return [x for x in ts if len(x.split()) <= max(JAGA_MIN, JAGA_AMBANG * dur)]


def v4b(P, D, pakai_wh=False):
    out = {}
    for i, p in P.items():
        k = [lit_es.pasca(x) for x in p['qwen'] + (p['wh'] if pakai_wh else []) if x and x.strip()]
        out[i] = lit_es.mbr_pilih_1(jaga(k, D[i]) or k)
    return out


def rover_kel(P, D, p_w, kel='wh', margin=0.0, t_ins=0.5):
    out = {}
    for i, p in P.items():
        qs = [kata(x) for x in jaga([lit_es.pasca(x) for x in p['qwen'] if x], D[i]) or p['qwen']]
        ws = [kata(x) for x in p[kel] if x] if p_w > 0 else []
        qs = [x for x in qs if x]
        ws = [x for x in ws if x]
        pool = qs + ws
        wt = [(1 - p_w) / max(1, len(qs))] * len(qs) + [p_w / max(1, len(ws))] * len(ws)
        out[i] = '' if not pool else (' '.join(pool[0]) if len(pool) == 1 else ' '.join(rover(pool, wt, margin, t_ins)))
    return out


def per_klip_err(R, H):
    """(galat, kata_ref) per klip memakai penilai resmi (skor per klip * panjang ref ternormalisasi)."""
    from skor_resmi import normalize_text
    e = {}
    for i in R:
        n = len(normalize_text(R[i]).split())
        e[i] = (wer({i: R[i]}, {i: H.get(i) or ''}) * n, n)
    return e


def boot_se(R, H0, H1, n=2000, seed=7):
    a, b = per_klip_err(R, H0), per_klip_err(R, H1)
    ids = list(R)
    rnd = random.Random(seed)
    ds = []
    for _ in range(n):
        s = [rnd.choice(ids) for _ in ids]
        N = sum(a[i][1] for i in s)
        ds.append((sum(b[i][0] for i in s) - sum(a[i][0] for i in s)) / N * 100)
    m = sum(ds) / len(ds)
    return (sum((x - m) ** 2 for x in ds) / (len(ds) - 1)) ** 0.5


def main():
    R, F = baca_ref()
    print(f'evaluator lipat: {len(R)} klip (A={sum(1 for f in F.values() if f=="A")}, B={sum(1 for f in F.values() if f=="B")}); r2ft = LIPAT (tanpa penutur uji)')
    D = durasi(R)
    print(f'DENYUT durasi terbaca {len(D)}/{len(R)}', flush=True)
    P = kolam(R, F)
    print(f'kandidat Qwen per klip: {sorted(set(len(p["qwen"]) for p in P.values()))} (v4b paket = 28)\n')

    def skor(H):
        return (wer(R, H) * 100, wer({i: R[i] for i in R if F[i] == 'A'}, H) * 100,
                wer({i: R[i] for i in R if F[i] == 'B'}, H) * 100)

    H_v4b = v4b(P, D)
    base = skor(H_v4b)
    print(f'{"rakitan":44s} {"penuh":>7s} {"delta":>7s} {"spk A":>7s} {"spk B":>7s}')
    print(f'{"v4b (MBR 28 Qwen + jaga) = yg dikirim":44s} {base[0]:7.2f} {"":>7s} {base[1]:7.2f} {base[2]:7.2f}')
    varian = [('v4b + 2 Whisper sbg kandidat MBR', v4b(P, D, True)),
              ('ROVER P_W 0 (MBR->ROVER saja)', rover_kel(P, D, 0.0)),
              ('ROVER P_W 0,10 (Whisper x2)', rover_kel(P, D, 0.10)),
              ('ROVER P_W 0,15 (Whisper x2)', rover_kel(P, D, 0.15)),
              ('** v5: ROVER P_W 0,25 (Whisper x2) **', rover_kel(P, D, 0.25)),
              ('ROVER P_W 0,25 (Whisper x4, resep 18 Sep)', rover_kel(P, D, 0.25, 'wh4'))]
    for nama, H in varian:
        print(f'DENYUT varian selesai: {nama}', file=sys.stderr, flush=True)
        s = skor(H)
        print(f'{nama:44s} {s[0]:7.2f} {s[0]-base[0]:+7.2f} {s[1]:7.2f} {s[2]:7.2f}')
    H_v5 = varian[4][1]
    s5 = skor(H_v5)
    se = boot_se(R, H_v4b, H_v5) * 1.32
    d, dA, dB = s5[0] - base[0], s5[1] - base[1], s5[2] - base[2]
    print(f'\n-- GERBANG v5 vs v4b (ditulis sebelum jalan) --')
    print(f'  delta {d:+.2f} poin · ambang -2 x 1,32 x SE_boot = {-2*se:.2f} · spk A {dA:+.2f} · spk B {dB:+.2f}')
    print(f'  VONIS: {"NYATA" if (d <= -2 * se and dA < 0 and dB < 0) else "TIDAK TERBUKTI di skala setara paket"}')


if __name__ == '__main__':
    main()
