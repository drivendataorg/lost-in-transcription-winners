#!/usr/bin/env python3
"""ABLASI WAKTU v6 (21 Sep) — lintasan mana yang dibuang agar VibeVoice (±43 mnt platform) muat, dgn rugi terkecil di rezim mirip-uji.
Waktu: v5 di platform = 101,6 mnt (log id-2266) ≈ replika host lambat 1.461 dtk dev × 3,82 (592/155) × 1,09/60 → mnt platform = dtk_dev × 0,0694.
Biaya dev-host-lambat (kemas_es 1745k6): r2ft 44 · r2ft_beam 114 · r2ft_tempo 132 · r1 75 · zs_none 40 · r2_beam 168 · r2 112 · wh_es 131 · zs_es 36 · wh_auto 135 · r2_tempo 257 · VibeVoice ±620.
v6 = ROVER Qwen 0,65 / Whisper 0,25 / VibeVoice ctx 0,10 atas anggota yang TERSISA. Sasaran platform <= 95 mnt → buang >= ±705 dtk-dev.
ATURAN PILIH (ditulis sebelum jalan): di antara set yang memenuhi waktu, pilih rugi terkecil di lengan k=8 (rata k=1 sbg pemecah seri).
Pakai: python3 harness/ablasi_v6.py <dir_hyp_zsbaru>. HANYA statistik."""
import multiprocessing as mp, os, random, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'kemas')]
import evaluator_lipat as E
import evaluator_keluarga3 as K3
from skor_resmi import wer
IDX = {'r2ft': [0], 'r2ft_beam': list(range(1, 9)), 'r2ft_tempo': [9, 10, 11], 'r2': [12], 'r2_beam': list(range(13, 21)),
       'r2_tempo': [21, 22, 23, 24], 'r1': [25], 'zs_none': [26], 'zs_es': [27]}
BIAYA = {'r2ft': 44, 'r2ft_beam': 114, 'r2ft_tempo': 132, 'r1': 75, 'zs_none': 40, 'r2_beam': 168, 'r2': 112, 'wh_es': 131, 'zs_es': 36, 'wh_auto': 135, 'r2_tempo': 257}
V5_DTK, VV_DTK, F = 1461, 620, 0.0694
SET = [(), ('r2_tempo',), ('r2_tempo', 'r2_beam'), ('r2_tempo', 'r2_beam', 'r2ft_tempo'), ('r2_tempo', 'r2_beam', 'r2ft_tempo', 'zs_es'),
       ('r2_tempo', 'r2_beam', 'r2', 'zs_es', 'r2ft_tempo'), ('r2_tempo', 'r2_beam', 'r2', 'r1'), ('r2_tempo', 'r2_beam', 'r2', 'zs_es', 'zs_none'),
       ('r2_tempo', 'r2ft_tempo', 'r2', 'r1', 'zs_es'), ('r2_tempo', 'r2_beam', 'r2ft_tempo', 'r1'), ('r2_tempo', 'r2_beam', 'wh_auto'),
       ('r2_tempo', 'r2_beam', 'r2ft_beam'), ('r2_tempo', 'r2ft_tempo', 'r2ft_beam', 'zs_es')]


def satu(a):
    q, w, n, dur, buang = a
    kq = [x for j, x in enumerate(q) if not any(j in IDX[b] for b in buang if b in IDX)]
    kw = [w[0]] + ([] if 'wh_auto' in buang else [w[1]])
    return K3.rover3(kq, kw, n, dur, 0.65, 0.25, 0.10)


def main():
    d = sys.argv[1]
    R, Fd = E.baca_ref(); D = E.durasi(R); P = E.kolam(R, Fd)
    N = K3.baca_jsonl(os.path.join(d, 'hyp_vv_ctx.jsonl')); ids = list(R); hasil = {}
    for k, seeds in ((1, (0,)), (8, (0, 1, 2))):
        for seed in seeds:
            grup = []
            for f in 'AB':
                s = sorted(i for i in ids if Fd[i] == f); random.Random(seed).shuffle(s)
                grup += [s[g:g + k] for g in range(0, len(s) - k + 1, k)]
            Rk = {n: ' '.join(R[i] for i in g) for n, g in enumerate(grup)}
            base = [([' '.join(P[i]['qwen'][j] for i in g) for j in range(28)], [' '.join(P[i]['wh'][j] for i in g) for j in range(2)],
                     [' '.join(N.get(i, '') for i in g)], sum(D[i] for i in g)) for g in grup]
            with mp.get_context('fork').Pool(max(1, os.cpu_count() or 2)) as pool:
                for s_ in SET:
                    H = dict(enumerate(pool.map(satu, [b + (s_,) for b in base], chunksize=1)))
                    hasil.setdefault((k, s_), []).append(wer(Rk, H) * 100)
            print(f'DENYUT k={k} seed={seed}', flush=True)
    a0 = sum(hasil[(1, ())]) / 1; c0 = sum(hasil[(8, ())]) / 3
    print(f'\nv6 penuh (tanpa buang) k=1 {a0:.2f} · k=8 {c0:.2f} · waktu platform ≈ {(V5_DTK + VV_DTK) * F:.0f} mnt\n')
    print(f'{"dibuang":58s} {"hemat":>6s} {"platform":>8s} {"k=1":>6s} {"k=8":>6s} {"rugi k8":>7s}')
    kand = []
    for s_ in SET:
        hemat = sum(BIAYA[b] for b in s_); mnt = (V5_DTK + VV_DTK - hemat) * F
        a = hasil[(1, s_)][0]; c = sum(hasil[(8, s_)]) / 3
        print(f'{"+".join(s_) or "(tidak ada)":58s} {hemat:6d} {mnt:7.0f}m {a:6.2f} {c:6.2f} {c-c0:+7.2f}')
        if mnt <= 95: kand.append((c, a, s_, mnt))
    if kand:
        c, a, s_, mnt = min(kand)
        print(f'\nVONIS pilih: buang {"+".join(s_)} → platform ≈{mnt:.0f} mnt · k=8 {c:.2f} (v5 penuh di lengan ini 9,37) · k=1 {a:.2f} (v5 8,87)')
    else:
        print('\nVONIS: tidak ada set yang muat 95 mnt')


if __name__ == '__main__':
    main()
