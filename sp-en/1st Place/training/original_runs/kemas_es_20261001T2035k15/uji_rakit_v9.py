#!/usr/bin/env python3
"""UJI PENENTU v9 (pra-daftar 24 Sep 05:35, jurnal) — dari dump kandidat paket (kand_v9.json, LIT_LOG_VERBOSE) di image resmi. HANYA statistik.
 (a) WER tiap anggota (penilai resmi = score.py normalisasi via lit_es.normalize_text) → sumber offset harness-vs-image.
 (b) RAKIT ULANG offline dgn lit_es.rover_keluarga_n_1 (fungsi paket; identik harness 0/300) dari dump → WAJIB identik 155/155 dgn keluaran paket
     (klip yg ROVER-nya kosong memakai fallback MBR paket → dikecualikan & DIHITUNG).
 (c) jumlah anggota = 18 Qwen / 2 Whisper / 1 VibeVoice / 1 Omni. (28 Sep v13: + Parakeet keluarga ke-4 bila ada di dump; rakit ulang ikut aturannya. 1 Okt v15: + Cohere keluarga ke-6 bobot w6. 29 Sep v14: + Phi-4 keluarga ke-5 bobot w5 dari dump.)
LOLOS (b)+(c) ⇒ perakitan v9 BENAR (exit 0). Gagal ⇒ exit 3.
Pakai: uji_rakit_v9.py <kand_v9.json> <ground_truth_dev.csv>"""
import csv, json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lit_es
K = json.load(open(sys.argv[1], encoding='utf-8'))
REF = {r['audio_filename']: r['transcript'] for r in csv.DictReader(open(sys.argv[2], encoding='utf-8'))}
names, dur, slot, final = K['names'], K['dur'], K['slot'], K['final']
PQ, PW, PN, PO = K['bobot']


def ed(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        c = [i]
        for j, y in enumerate(b, 1): c.append(min(p[j] + 1, c[j - 1] + 1, p[j - 1] + (x != y)))
        p = c
    return p[-1]


def wer(hyp):
    e = n = 0
    for nm, h in zip(names, hyp):
        r = lit_es.normalize_text(REF[nm]).split(); e += ed(r, lit_es.normalize_text(h).split()); n += len(r)
    return 100 * e / max(n, 1)


print('(a) WER per anggota (image, penilai resmi):')
for k in K['urut_q'] + K['urut_w'] + [x for x in ('vibevoice', 'omni', 'parakeet', 'phi4', 'cohere') if x in slot]:
    print(f'   {k:16s} {wer(slot[k]):6.2f}')
print(f'   {"KELUARAN paket":16s} {wer(final):6.2f}')
aq = [slot[k] for k in K['urut_q']]; aw = [slot[k] for k in K['urut_w']]
av = [slot['vibevoice']] if 'vibevoice' in slot else []; ao = [slot['omni']] if 'omni' in slot else []
nq, nw, nv, no = len(aq), len(aw), len(av), len(ao)
# 25 Sep v10k: tanpa base ⇒ zs_none absen ⇒ Qwen 17 (env ANGGOTA_Q; bawaan 18 = v9/v10)
ok_c = (nq, nw, nv, no) == (int(os.environ.get('ANGGOTA_Q', '18')), 2, 1, 1)
print(f'(c) anggota: Qwen {nq} · Whisper {nw} · VibeVoice {nv} · Omni {no} → {"OK" if ok_c else "SALAH"}')
sama = beda = kosong = 0; npk = np4 = 0; PKM = K.get('pk_maks', 60.0)
for i in range(len(names)):
    QM = K.get('qt_maks')   # v14tq: anggota r2ft_tempo HANYA klip ≤ qt_maks (= inferensi_v14tq)
    qi = [slot[k][i] for k in K['urut_q'] if QM is None or not (k.startswith('r2ft_tempo') and (dur[i] > QM or not slot[k][i].strip()))]
    fam = [(qi, PQ), ([a[i] for a in aw], PW), ([a[i] for a in av], PN), ([a[i] for a in ao], PO)]
    if 'parakeet' in slot and dur[i] <= PKM and slot['parakeet'][i].strip():   # v13: keluarga ke-4 Parakeet 0,12, lainnya ×0,88 (= inferensi_v13)
        fam = [(t, b * 0.88) for t, b in fam] + [([slot['parakeet'][i]], 0.12)]; npk += 1
    OT = K.get('omni_tta') or {}
    if OT and dur[i] <= K.get('otta_maks', 60) and all(OT[t][i].strip() for t in OT):   # v14t: Omni + tempo di klip ≤ OTTA_MAKS (= inferensi_v14t)
        fam[3] = (fam[3][0] + [OT[t][i] for t in OT], fam[3][1]); ntt = globals().get('ntt', 0) + 1; globals()['ntt'] = ntt
    if 'phi4' in slot and slot['phi4'][i].strip():   # v14: keluarga ke-5 Phi-4 W5 di semua klip dgn teks (= inferensi_v14)
        W5 = K['w5']; fam = [(t, b * (1 - W5)) for t, b in fam] + [([slot['phi4'][i]], W5)]; np4 += 1
    if 'cohere' in slot and slot['cohere'][i].strip():   # v15: keluarga ke-6 Cohere W6 di semua klip dgn teks (= inferensi_v15 / evaluator K6)
        W6 = K['w6']; fam = [(t, b * (1 - W6)) for t, b in fam] + [([slot['cohere'][i]], W6)]; globals()['nc6'] = globals().get('nc6', 0) + 1
    h = lit_es.rover_keluarga_n_1(fam, dur[i])
    if not h: kosong += 1; continue
    sama += h == final[i]; beda += h != final[i]
ok_b = beda == 0 and sama + kosong == len(names)
print(f'(b) rakit ulang offline: identik {sama} · beda {beda} · ROVER-kosong (fallback MBR) {kosong} → {"OK" if ok_b else "SALAH"}')
v8 = [lit_es.rover_keluarga3_1([a[i] for a in aq], [a[i] for a in aw], [a[i] for a in av], dur[i]) or final[i] for i in range(len(names))]
print(f'INFO v8c dari kandidat yang SAMA (bobot 0,65/0,25/0,10, tanpa Omni): {wer(v8):.2f} · v9 {wer(final):.2f}')
if 'parakeet' in slot:
    v12 = [lit_es.rover_keluarga_n_1([([a[i] for a in aq], PQ), ([a[i] for a in aw], PW), ([a[i] for a in av], PN), ([a[i] for a in ao], PO)], dur[i]) or final[i] for i in range(len(names))]
    print(f'INFO v13: Parakeet ikut di {npk}/{len(names)} klip (≤{PKM:g} dtk) · v12 dari kandidat yang SAMA {wer(v12):.2f} · v13 {wer(final):.2f} (dev TERCEMAR — validasi pipa)')
if 'phi4' in slot:
    v13 = []
    for i in range(len(names)):
        fam = [([a[i] for a in aq], PQ), ([a[i] for a in aw], PW), ([a[i] for a in av], PN), ([a[i] for a in ao], PO)]
        if 'parakeet' in slot and dur[i] <= PKM and slot['parakeet'][i].strip(): fam = [(t, b * 0.88) for t, b in fam] + [([slot['parakeet'][i]], 0.12)]
        v13.append(lit_es.rover_keluarga_n_1(fam, dur[i]) or final[i])
    print(f'INFO v14: Phi-4 ikut di {np4}/{len(names)} klip (w5 {K["w5"]}) · v13 dari kandidat yang SAMA {wer(v13):.2f} · v14 {wer(final):.2f} (dev TERCEMAR — validasi pipa)')
if 'cohere' in slot: print(f"INFO v15: Cohere ikut di {globals().get('nc6', 0)}/{len(names)} klip (w6 {K['w6']})")
if K.get('omni_tta'): print(f"INFO v14t: Omni TTA ikut di {globals().get('ntt', 0)}/{len(names)} klip · tempo {list(K['omni_tta'])}")
print('VONIS uji penentu v9: ' + ('LOLOS — perakitan v9 benar' if ok_b and ok_c else 'GAGAL — bug perakitan'))
sys.exit(0 if ok_b and ok_c else 3)
