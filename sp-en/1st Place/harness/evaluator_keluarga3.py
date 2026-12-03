#!/usr/bin/env python3
"""KELUARGA KETIGA di evaluator lipat (21 Sep): apakah Voxtral-Small / VibeVoice-ASR (ZS) menambah nilai di atas v5 sebagai keluarga ROVER?
Skala = evaluator_lipat (kolam v4b 28 Qwen dgn r2ft-LIPAT + Whisper lv3_es/lv3_auto), 155 klip, penilai resmi.
GERBANG (ditulis SEBELUM hasil dekode ada, 21 Sep):
  Konfigurasi PRA-DAFTAR per kandidat: Qwen 0,60 / Whisper 0,25 / Baru 0,15 (anggota baru = varian auto+es atau auto+ctx, bobot dibagi rata).
  NYATA hanya bila delta(konfig - v5) <= -2 x 1,32 x SE_boot DAN kedua penutur membaik. Kisi (0,10/0,15/0,20/0,25 diambil dari Qwen) = INFO saja.
  Juga dicetak: tiap varian sendirian (+pasca) utk rujukan skala ini.
Pakai: python3 harness/evaluator_keluarga3.py <dir_hyp_zsbaru>   (hyp_vox_auto/es.jsonl, hyp_vv_auto/ctx.jsonl). Keluaran HANYA statistik."""
import collections, json, os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__))), os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'kemas')]
import evaluator_lipat as E
import lit_es
from rover_keluarga import kunci
from skor_resmi import wer


def baca_jsonl(p):
    return {kunci(json.loads(l)['id']): json.loads(l).get('text') or '' for l in open(p, encoding='utf-8') if l.strip()}


def rover3(q, w, n, dur, pq, pw, pn):
    batas = max(E.JAGA_MIN, E.JAGA_AMBANG * dur)
    qp = [lit_es.pasca(x) for x in q if x]
    fam = [[lit_es.kata(x) for x in ([x for x in qp if len(x.split()) <= batas] or q)],
           [lit_es.kata(x) for x in w if x and len(lit_es.pasca(x).split()) <= batas],
           [lit_es.kata(x) for x in n if x and len(lit_es.pasca(x).split()) <= batas]]
    fam = [[x for x in f if x] for f in fam]
    pool, wt = [], []
    for f, p in zip(fam, (pq, pw, pn)):
        if p > 0:
            pool += f; wt += [p / max(1, len(f))] * len(f)
    if not pool: return ''
    if len(pool) == 1: return ' '.join(pool[0])
    return ' '.join(lit_es.rover(pool, wt, 0.0, 0.5))


def main():
    d = sys.argv[1]
    R, F = E.baca_ref(); D = E.durasi(R); P = E.kolam(R, F)
    N = {v: baca_jsonl(os.path.join(d, f'hyp_{v}.jsonl')) for v in ('vox_auto', 'vox_es', 'vv_auto', 'vv_ctx')}
    print(f'DENYUT kolam {len(P)} klip · varian baru {[(k, len(v)) for k, v in N.items()]}', flush=True)
    A = [i for i in R if F[i] == 'A']; B = [i for i in R if F[i] == 'B']
    sk = lambda H: (wer(R, H) * 100, wer({i: R[i] for i in A}, H) * 100, wer({i: R[i] for i in B}, H) * 100)
    print('\n-- sendirian (skala evaluator lipat, 155 klip) --')
    for v, H in N.items():
        s, sp = sk(H), sk({i: lit_es.pasca(H.get(i, '')) for i in R})
        from skor_resmi import normalize_text
        rasio = sum(len(normalize_text(H.get(i, '')).split()) for i in R) / sum(len(normalize_text(R[i]).split()) for i in R)
        nonlat = sum(sum(1 for c in H.get(i, '') if ord(c) > 0x24F) for i in R) / max(1, sum(len(H.get(i, '')) for i in R))
        klip_melar = sum(1 for i in R if len(H.get(i, '').split()) > 2 * max(1, len(R[i].split())))
        print(f'  {v:9s} WER {s[0]:6.2f} (+pasca {sp[0]:6.2f}) · spk A {s[1]:6.2f} · B {s[2]:6.2f} · rasio panjang {rasio:.2f} · huruf non-Latin {nonlat*100:.1f}% · klip >2x ref {klip_melar}')
    v5 = {i: lit_es.rover_keluarga_1(P[i]['qwen'], P[i]['wh'], D[i], 0.25) for i in R}
    b = sk(v5); print(f'\n  v5 (Qwen 0,75 / Whisper 0,25) = {b[0]:.2f} · A {b[1]:.2f} · B {b[2]:.2f}')
    for nama, vs in (('Voxtral (auto+es)', ('vox_auto', 'vox_es')), ('VibeVoice (auto+ctx)', ('vv_auto', 'vv_ctx')), ('Voxtral+VibeVoice (4)', ('vox_auto', 'vox_es', 'vv_auto', 'vv_ctx')),
                     ('INFO pasca-hasil: VibeVoice ctx saja', ('vv_ctx',))):   # ditambah SETELAH hasil sendirian terlihat (vv_auto rusak di penutur 2) — bukan keputusan
        print(f'\n-- keluarga ketiga: {nama} --')
        for pn in (0.10, 0.15, 0.20, 0.25):
            H = {i: rover3(P[i]['qwen'], P[i]['wh'], [N[v].get(i, '') for v in vs], D[i], 0.75 - pn, 0.25, pn) for i in R}
            s = sk(H); tanda = '  <- PRA-DAFTAR' if pn == 0.15 else ''
            print(f'  Qwen {0.75-pn:.2f} / Wh 0,25 / Baru {pn:.2f}: {s[0]:6.2f} ({s[0]-b[0]:+.2f}) · A {s[1]-b[1]:+.2f} · B {s[2]-b[2]:+.2f}{tanda}')
            if pn == 0.15:
                se = E.boot_se(R, v5, H) * 1.32; dd = s[0] - b[0]
                ok = dd <= -2 * se and s[1] < b[1] and s[2] < b[2]
                print(f'  VONIS {nama}: {"NYATA" if ok else "TIDAK TERBUKTI"} · delta {dd:+.2f} · ambang {-2*se:.2f}')


if __name__ == '__main__':
    main()
