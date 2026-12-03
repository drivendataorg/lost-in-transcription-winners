#!/usr/bin/env python3
"""OMNI SEBAGAI INTI KEDUA (23 Sep): apakah Qwen3-Omni-30B + LoRA Bangor menambah nilai di atas paket v8c?
BEDA MENDASAR dari uji keluarga ke-4 (NeMo, +0,04 = jenuh): NeMo adalah anggota ZS LEMAH (WER sendiri 26,07),
sedangkan Omni+LoRA adalah **INTI TERLATIH yang MENGALAHKAN r3** (dev 10,15 vs 10,51, diukur `omni_es 1528o2`).
Kelas "inti kedua berarsitektur lain yang dilatih" BELUM PERNAH kita uji — seluruh 18 anggota kolam Qwen kita satu
garis keturunan (r2→r3→r3ft). Di jv, kelas inilah yang memberi −0,0110 papan (v10 0,2335 #5 → v13 0,2225 #3).
PENJAGA LOOP WAJIB: hip Omni mentah 31,22 → 11,17 setelah run ≥6 kata identik diringkas (−20,05 poin). Peringkas yang
sama (`jaga_unit` v8c) diterapkan di sini SEBELUM hip masuk kolam; tanpa itu angka rakitan tak terbaca.
Skala = lengan TEKS evaluator_v7 (kolam Qwen 'v7-18' = r3ft greedy + r3ft beam-8 + r3 beam-8 + zs_none, Whisper×2, VibeVoice ctx),
155 klip devset, penilai resmi, k=1 (1 acakan) + k=8 (3 acakan), lipatan penutur A/B — sama persis dgn evaluator_v7.py.
Baseline = konfigurasi paket v8c di lengan ini: Qwen 0,65 / Whisper 0,25 / VibeVoice 0,10 (margin 0, T_INS 0,5, penjaga durasi klip).
Anggota NeMo yang dipakai HANYA park_auto (parakeet-tdt-0.6b-v3); canary_es/canary_en sudah gugur di saringan kewarasan (WER > 45).
GERBANG (pra-daftar, ditulis SEBELUM dijalankan): konfigurasi PRA-DAFTAR = Qwen 0,45 / Whisper 0,22 / VibeVoice 0,08 /
 **Omni 0,25**. Dasar bobot: Omni sendirian setara inti kita (10,15 vs r3 10,51), jadi ia pantas bobot sekelas keluarga
 utama — bukan bobot anggota pinggiran seperti NeMo. LOLOS hanya bila Δ(konfig − v8c) ≤ −0,15 DAN kedua lipatan membaik.
 Kisi bobot Omni (0,10/0,20/0,25/0,35, diambil dari porsi Qwen) = INFORMASI saja, bukan dasar keputusan.
Kelengkapan: hip Omni WAJIB menutup 155 klip; kurang satu pun → berhenti NYARING (tanpa fallback senyap), sebab keluarga
bolong membuat vonis tak terbaca. Keluaran HANYA statistik — tak pernah potongan teks hipotesis/rujukan.
Uji kering: LIT_KERING=1 python3 harness/evaluator_omni.py <dir_hyp_nemo> <dir_r3ft_out> <dir_zsbaru>
  → validasi semua jalur berkas + kewarasan tabel konfigurasi, lalu keluar 0 TANPA menghitung
  (pelajaran 22 Sep: evaluator mati di CPU Verda setelah 15 mnt karena KeyError konfigurasi).
Pakai: python3 harness/evaluator_omni.py <dir_hyp_omni> <dir_r3ft_out> <dir_zsbaru>
  <dir_hyp_omni>  : berisi hyp_dev_omni_lora.tsv (nama<TAB>teks, keluaran jobs/omni_es)
  <dir_r3ft_out>  : keluaran job r3ft (hyp_{A,B}_base.tsv, hyp_{A,B}_{0.90,0.95,1.05}.tsv, nbest_{A,B}.tsv,
                    hyp_r3_none.tsv, hyp_r3_t{0.90,0.95,1.05,1.10}.tsv, nbest_r3_semua.tsv) — argumen 1 evaluator_v7
  <dir_zsbaru>    : berisi hyp_vv_ctx.jsonl (VibeVoice ZS konteks) — argumen 2 evaluator_v7
"""
import multiprocessing as mp
import os
import random
import shutil
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)),
                os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'kemas')]
import evaluator_lipat as E            # noqa: E402
import evaluator_keluarga3 as K3       # noqa: E402
import grid_v6 as G                    # noqa: E402
import lit_es                          # noqa: E402
from rover_keluarga import baca_hyp    # noqa: E402
from skor_resmi import normalize_text, wer   # noqa: E402

VARIAN = ('omni_lora',)               # omni_zs tersedia juga, tetapi yang diuji = inti terlatih


def ringkas_loop(t, n=6):
    """Peringkas loop identik `jaga_unit` (kemas/inferensi.py v8c) & cabang 'ringkas' evaluator_v8.
    WAJIB utk Omni: mentah 31,22 → 11,17 (−20,05) pada dev155."""
    w = t.split()
    o = []
    i = 0
    while i < len(w):
        j = i
        while j < len(w) and w[j].lower() == w[i].lower():
            j += 1
        o += w[i:j] if j - i < n else [w[i]]
        i = j
    return ' '.join(o)
DASAR = 'v8c (Qwen 0,65 / Wh 0,25 / VV 0,10)'
PRA = '** PRA-DAFTAR: Q 0,45 / Wh 0,22 / VV 0,08 / Omni 0,25 **'
KISI_NEMO = (0.10, 0.20, 0.25, 0.35)
# (nama, (bobot Qwen, Whisper, VibeVoice, NeMo)); kisi = bobot NeMo diambil dari porsi Qwen (VV tetap 0,10) = INFO saja
KONF = [(DASAR, (0.65, 0.25, 0.10, 0.00)), (PRA, (0.45, 0.22, 0.08, 0.25))]
_ko = lambda x: f'{x:.2f}'.replace('.', ',')       # gaya angka Indonesia di keluaran
KONF += [(f'INFO kisi Omni {_ko(p)} (Q {_ko(0.65 - p)} / Wh 0,25 / VV 0,10)', (round(0.65 - p, 10), 0.25, 0.10, p))
         for p in KISI_NEMO]


def periksa_konf():
    """Kewarasan tabel konfigurasi SEBELUM kerja berat: nama unik, bobot tak negatif, jumlah bobot = 1."""
    nama = [n for n, _ in KONF]
    if len(set(nama)) != len(nama):
        raise SystemExit('KONF: nama konfigurasi ganda — vonis akan menunjuk baris yang salah')
    for n, b in KONF:
        if len(b) != 4 or any(x < 0 for x in b):
            raise SystemExit(f'KONF: bobot cacat pada "{n}" = {b}')
        if abs(sum(b) - 1.0) > 1e-9:
            raise SystemExit(f'KONF: jumlah bobot "{n}" = {sum(b):.4f}, bukan 1,00')
    for n in (DASAR, PRA):
        if n not in nama:
            raise SystemExit(f'KONF: baris "{n}" hilang dari tabel — vonis tak bisa dihitung')


def jalur_wajib(dn, d3, dz):
    """Semua berkas yang akan dibuka (kolam evaluator_lipat + kolam r3/r3ft v7 + VibeVoice + NeMo)."""
    p = [E.AKAR / f'data/fold/eval_{f}.tsv' for f in 'AB']
    p += [E.FOLD / f'hyp_{f}_base.tsv' for f in 'AB']
    p += [E.FOLD / f'hyp_{f}_{s}.tsv' for f in 'AB' for s in ('0.90', '0.95', '1.05')]
    p += [E.NB / f'nbest_{f}.tsv' for f in 'AB'] + [E.NB / 'nbest_r2_semua.tsv']
    p += [E.QW / f'hyp_{n}.tsv' for n in ('r2_none', 'r1_none', 'base_none', 'base_es',
                                          'r2_t0.90', 'r2_t0.95', 'r2_t1.05', 'r2_t1.10')]
    p += [E.WH / f'hyp_{n}.tsv' for n in ('lv3_es', 'lv3_auto', 'turbo_auto', 'lv3_en')]
    p += [os.path.join(d3, f'hyp_{f}_base.tsv') for f in 'AB']
    p += [os.path.join(d3, f'hyp_{f}_{s}.tsv') for f in 'AB' for s in ('0.90', '0.95', '1.05')]
    p += [os.path.join(d3, f'nbest_{f}.tsv') for f in 'AB']
    p += [os.path.join(d3, 'hyp_r3_none.tsv'), os.path.join(d3, 'nbest_r3_semua.tsv')]
    p += [os.path.join(d3, f'hyp_r3_t{s}.tsv') for s in ('0.90', '0.95', '1.05', '1.10')]
    p += [os.path.join(dz, 'hyp_vv_ctx.jsonl')]
    p += [os.path.join(dn, f'hyp_dev_{v}.tsv') for v in VARIAN]
    return [str(x) for x in p]


def uji_kering(dn, d3, dz):
    """LIT_KERING=1: hanya validasi (berkas, direktori klip, ffprobe, tabel konfigurasi) lalu keluar 0."""
    kurang = [x for x in jalur_wajib(dn, d3, dz) if not os.path.exists(x)]
    lain = []
    if not os.path.isdir(str(E.KLIP)):
        lain.append(f'direktori klip tak ada: {E.KLIP} (atur LIT_KLIP)')
    if shutil.which('ffprobe') is None:
        lain.append('ffprobe tak ada di PATH (dipakai evaluator_lipat.durasi)')
    print(f'UJI KERING · berkas diperiksa {len(jalur_wajib(dn, d3, dz))} · hilang {len(kurang)} · konfigurasi {len(KONF)}')
    for x in kurang:
        print(f'  HILANG {x}')
    for x in lain:
        print(f'  MASALAH {x}')
    if kurang or lain:
        raise SystemExit(2)
    print('UJI KERING LULUS: semua jalur ada, tabel konfigurasi waras (bobot berjumlah 1, nama unik)')
    return 0


def satu(a):
    """Satu grup klip → teks rakitan ROVER 4 keluarga (Qwen wajib keluarga ke-0: di situ pasca+penjaga durasi berlaku)."""
    q, w, vv, nm, dur, (pq, pw, pv, pn) = a
    return G.rover_n([(q, pq), (w, pw), (vv, pv), (nm, pn)], dur)


def main():
    if len(sys.argv) < 4:
        raise SystemExit('Pakai: evaluator_omni.py <dir_hyp_omni> <dir_r3ft_out> <dir_zsbaru>')
    dn, d3, dz = sys.argv[1], sys.argv[2], sys.argv[3]
    periksa_konf()
    if os.environ.get('LIT_KERING') == '1':
        return uji_kering(dn, d3, dz)
    kurang = [x for x in jalur_wajib(dn, d3, dz) if not os.path.exists(x)]
    if kurang:
        raise SystemExit(f'berkas hilang ({len(kurang)}), yang pertama: {kurang[0]}')

    R, F = E.baca_ref()
    D = E.durasi(R)
    P = E.kolam(R, F)
    def _baca_omni(p):
        h = {}
        for l in open(p, encoding='utf-8'):
            q = l.rstrip('\n').split('\t')
            if len(q) >= 2:
                h[os.path.splitext(q[0])[0]] = ringkas_loop(q[1])
        return h
    NM = {v: _baca_omni(os.path.join(dn, f'hyp_dev_{v}.tsv')) for v in VARIAN}
    VV = K3.baca_jsonl(os.path.join(dz, 'hyp_vv_ctx.jsonl'))
    # 23 Sep (setelah run 1104k4 gagal): klip ABSEN = cacat berkas → batal; klip ADA tapi teksnya KOSONG = perilaku wajar
    # anggota ZS (Whisper & VibeVoice juga mengosongkan sesekali) dan sudah ditangani ROVER (kandidat kosong disaring).
    # Ambang kosong mengikuti saringan kewarasan pra-daftar job nemo_es: >10 klip kosong = anggota rusak, bukan lemah.
    absen = {v: sum(1 for i in R if i not in NM[v]) for v in VARIAN}
    kosong = {v: sum(1 for i in R if i in NM[v] and not NM[v][i].strip()) for v in VARIAN}
    print(f'DENYUT kolam {len(P)} klip · Omni {[(v, len(NM[v])) for v in VARIAN]} · VibeVoice {len(VV)} '
          f'· absen {absen} · kosong {kosong}', flush=True)
    if any(absen.values()):
        raise SystemExit(f'hip Omni ABSEN utk sebagian klip {absen} — berkas cacat, vonis dibatalkan')
    if any(n > 10 for n in kosong.values()):
        raise SystemExit(f'hip Omni kosong di >10 klip {kosong} — anggota rusak (saringan pra-daftar), vonis dibatalkan')

    # kolam Qwen 'v7-18' persis evaluator_v7: r3ft greedy + r3ft beam-8 + r3 beam-8 + zs_none = 18 anggota
    g = {f: baca_hyp(os.path.join(d3, f'hyp_{f}_base.tsv')) for f in 'AB'}
    nb = {f: E.baca_nbest(os.path.join(d3, f'nbest_{f}.tsv')) for f in 'AB'}
    nb3 = E.baca_nbest(os.path.join(d3, 'nbest_r3_semua.tsv'))
    Q18 = {}
    for i in R:
        ft = [g[F[i]][i]] + nb[F[i]][i]
        Q18[i] = ft[:9] + nb3[i] + [P[i]['qwen'][26]]
    n_ang = sorted({len(Q18[i]) for i in R})
    print(f'anggota Qwen per klip (v7-18): {n_ang}', flush=True)
    if n_ang != [18]:
        raise SystemExit(f'kolam Qwen tidak 18 anggota di semua klip: {n_ang}')

    A = [i for i in R if F[i] == 'A']
    B = [i for i in R if F[i] == 'B']
    sk = lambda H: (wer(R, H) * 100, wer({i: R[i] for i in A}, H) * 100, wer({i: R[i] for i in B}, H) * 100)

    print('\n-- anggota NeMo sendirian (155 klip, k=1, penilai resmi) --')
    for v in VARIAN:
        H = {i: NM[v].get(i, '') for i in R}
        s = sk(H)
        sp = sk({i: lit_es.pasca(H[i]) for i in R})
        rasio = (sum(len(normalize_text(H[i]).split()) for i in R)
                 / sum(len(normalize_text(R[i]).split()) for i in R))
        nonlat = sum(sum(1 for c in H[i] if ord(c) > 0x24F) for i in R) / max(1, sum(len(H[i]) for i in R))
        melar = sum(1 for i in R if len(H[i].split()) > 2 * max(1, len(R[i].split())))
        print(f'  {v:10s} WER {s[0]:6.2f} (+pasca {sp[0]:6.2f}) · spk A {s[1]:6.2f} · B {s[2]:6.2f} · '
              f'rasio panjang {rasio:.2f} · huruf non-Latin {nonlat * 100:.1f}% · klip >2x ref {melar}')

    ids = list(R)
    S = {}
    for k, seeds in ((1, (0,)), (8, (0, 1, 2))):
        for seed in seeds:
            grup = []
            for f in 'AB':
                s = sorted(i for i in ids if F[i] == f)
                random.Random(seed).shuffle(s)
                grup += [(f, s[x:x + k]) for x in range(0, len(s) - k + 1, k)]
            tugas = []
            for f, gg in grup:
                q = [' '.join(Q18[i][j] for i in gg) for j in range(18)]
                w = [' '.join(P[i]['wh'][j] for i in gg) for j in range(2)]
                vv = [' '.join(VV.get(i, '') for i in gg)]
                nm = [' '.join(NM[v].get(i, '') for i in gg) for v in VARIAN]
                tugas.append((f, ' '.join(R[i] for i in gg), (q, w, vv, nm, sum(D[i] for i in gg))))
            with mp.get_context('fork').Pool(max(1, os.cpu_count() or 2)) as pool:
                for nama, bobot in KONF:
                    H = pool.map(satu, [t[2] + (bobot,) for t in tugas], chunksize=1)
                    for lip in ('A', 'B', 'all'):
                        Rr = {n: t[1] for n, t in enumerate(tugas) if lip == 'all' or t[0] == lip}
                        S.setdefault((k, nama, lip), []).append(wer(Rr, {n: H[n] for n in Rr}) * 100)
            print(f'DENYUT k={k} seed={seed}', flush=True)

    m = lambda k, n, l: sum(S[(k, n, l)]) / len(S[(k, n, l)])
    print(f'\n{"konfigurasi":46s} {"k1":>6s} {"k8":>6s} {"Δk8":>6s} {"ΔA":>6s} {"ΔB":>6s}')
    for nama, _ in KONF:
        print(f'{nama:46s} {m(1, nama, "all"):6.2f} {m(8, nama, "all"):6.2f} '
              f'{m(8, nama, "all") - m(8, DASAR, "all"):+6.2f} {m(8, nama, "A") - m(8, DASAR, "A"):+6.2f} '
              f'{m(8, nama, "B") - m(8, DASAR, "B"):+6.2f}')
    d = m(8, PRA, 'all') - m(8, DASAR, 'all')
    dA = m(8, PRA, 'A') - m(8, DASAR, 'A')
    dB = m(8, PRA, 'B') - m(8, DASAR, 'B')
    lolos = d <= -0.15 and dA < 0 and dB < 0
    print(f'\nVONIS gerbang: {"LOLOS" if lolos else "TIDAK LOLOS"} · Δk8 {d:+.2f} · A {dA:+.2f} · B {dB:+.2f}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
