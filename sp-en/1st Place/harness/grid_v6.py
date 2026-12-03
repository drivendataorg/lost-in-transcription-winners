#!/usr/bin/env python3
"""GRID BOBOT v6 (22 Sep) — komposisi & bobot keluarga di lengan panjang k=8 (3 acakan) + k=1, anggota Qwen = SET v6 (18; tanpa r2ft_tempo/r2/r2_tempo/r1/zs_es),
Whisper×2, VibeVoice ctx, opsional Voxtral (es / auto+es). Bobot Qwen = sisa. Anti-optimisme: pilih di lipatan penutur A → nilai di B, dan sebaliknya (silang);
yang dilaporkan sbg estimasi = rata silang. Proyeksi papan = 12,24 × (lengan k8 konfigurasi / v5 9,37). HANYA statistik.
Pakai: python3 harness/grid_v6.py <dir_hyp_zsbaru>"""
import itertools, multiprocessing as mp, os, random, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'kemas')]
import evaluator_lipat as E
import evaluator_keluarga3 as K3
import ablasi_v6 as A
import lit_es
from skor_resmi import wer
BUANG = {j for b in ('r2_tempo', 'r2ft_tempo', 'r2', 'r1', 'zs_es') for j in A.IDX[b]}
VOX = {'none': (), 'es': ('vox_es',), 'dua': ('vox_auto', 'vox_es')}
KONF = [(pw, pv, vx, px) for pw in (0.20, 0.25, 0.30, 0.35) for pv in (0.05, 0.10, 0.15) for vx, px in (('none', 0.0), ('es', 0.05), ('es', 0.10), ('dua', 0.10))]


def rover_n(fams, dur):
    batas = max(E.JAGA_MIN, E.JAGA_AMBANG * dur); pool, wt, ab = [], [], []
    for k, fam in enumerate(fams):
        teks, p = fam[0], fam[1]; tanpa_hapus = len(fam) > 2 and fam[2] == 'tanpa_hapus'   # 28 Sep pra-daftar 8
        if p <= 0: continue
        if k == 0:
            qp = [lit_es.pasca(x) for x in teks if x]; f = [lit_es.kata(x) for x in ([x for x in qp if len(x.split()) <= batas] or teks)]
        else:
            f = [lit_es.kata(x) for x in teks if x and len(lit_es.pasca(x).split()) <= batas]
        f = [x for x in f if x]; pool += f; wt += [p / max(1, len(f))] * len(f); ab += [tanpa_hapus] * len(f)
    if not pool: return ''
    return ' '.join(pool[0]) if len(pool) == 1 else ' '.join(lit_es.rover(pool, wt, 0.0, 0.5, abstain=ab if any(ab) else None))


def satu(a):
    q, w, vv, vx, dur, (pw, pv, vk, px) = a
    return rover_n([(q, 1 - pw - pv - px), (w, pw), (vv, pv), (vx[vk], px)], dur)


def main():
    d = sys.argv[1]; R, F = E.baca_ref(); D = E.durasi(R); P = E.kolam(R, F)
    N = {v: K3.baca_jsonl(os.path.join(d, f'hyp_{v}.jsonl')) for v in ('vv_ctx', 'vox_auto', 'vox_es')}
    ids = list(R); S = {}   # S[(k, konf, lipatan)] = [wer per acakan]
    base = {}
    for k, seeds in ((1, (0,)), (8, (0, 1, 2))):
        for seed in seeds:
            grup = []
            for f in 'AB':
                s = sorted(i for i in ids if F[i] == f); random.Random(seed).shuffle(s)
                grup += [(f, s[g:g + k]) for g in range(0, len(s) - k + 1, k)]
            tugas = []
            for f, g in grup:
                q = [' '.join(P[i]['qwen'][j] for i in g) for j in range(28) if j not in BUANG]
                w = [' '.join(P[i]['wh'][j] for i in g) for j in range(2)]
                vv = [' '.join(N['vv_ctx'].get(i, '') for i in g)]
                vx = {kk: [' '.join(N[v].get(i, '') for i in g) for v in vs] for kk, vs in VOX.items()}
                tugas.append((f, ' '.join(R[i] for i in g), (q, w, vv, vx, sum(D[i] for i in g))))
            with mp.get_context('fork').Pool(max(1, os.cpu_count() or 2)) as pool:
                for kf in KONF:
                    H = pool.map(satu, [t[2] + (kf,) for t in tugas], chunksize=1)
                    for lip in 'AB':
                        Rr = {n: t[1] for n, t in enumerate(tugas) if t[0] == lip}; Hh = {n: H[n] for n in Rr}
                        S.setdefault((k, kf, lip), []).append(wer(Rr, Hh) * 100)
                    Rr = {n: t[1] for n, t in enumerate(tugas)}; S.setdefault((k, kf, 'all'), []).append(wer(Rr, dict(enumerate(H))) * 100)
            print(f'DENYUT k={k} seed={seed}', flush=True)
    m = lambda k, kf, l: sum(S[(k, kf, l)]) / len(S[(k, kf, l)])
    v6 = (0.25, 0.10, 'none', 0.0)
    print(f'\nv6 terpasang (Wh 0,25 / VV 0,10): k1 {m(1, v6, "all"):.2f} · k8 {m(8, v6, "all"):.2f} (A {m(8, v6, "A"):.2f} · B {m(8, v6, "B"):.2f})')
    top = sorted(KONF, key=lambda kf: m(8, kf, 'all'))[:8]
    print('\n8 terbaik di k8 (semua):  Wh   VV   Vox        k1     k8   proyeksi')
    for kf in top: print(f'   {kf[0]:.2f} {kf[1]:.2f} {kf[2]:>4s}{kf[3]:.2f}  {m(1, kf, "all"):6.2f} {m(8, kf, "all"):6.2f}  {12.24 * m(8, kf, "all") / 9.37:.4f}')
    # silang: pilih di A → nilai B; pilih di B → nilai A
    pa = min(KONF, key=lambda kf: m(8, kf, 'A')); pb = min(KONF, key=lambda kf: m(8, kf, 'B'))
    silang = (m(8, pa, 'B') - m(8, v6, 'B') + m(8, pb, 'A') - m(8, v6, 'A')) / 2
    print(f'\nSILANG: pilih@A {pa} → B {m(8, pa, "B"):.2f} (v6 {m(8, v6, "B"):.2f}) · pilih@B {pb} → A {m(8, pb, "A"):.2f} (v6 {m(8, v6, "A"):.2f})')
    print(f'VONIS: untung tuning bobot/komposisi terhadap v6 (estimasi silang, lengan k8) = {silang:+.2f} poin')


if __name__ == '__main__':
    main()
