#!/usr/bin/env python3
# audit_py: izinkan T
"""139_gerbang_w1.py — GERBANG SILANG tuas W1 hakim akustik (pra-registrasi RENCANA-V2 28 Sep 23:4x).
Per varian (skoring×N) dan per fold (C2/C5), vs acuan wj3_fa2: Δ WER penuh · Δ sub-lain · Δ (nonid+sisipan) [poin WER penuh, negatif = membaik].
Penggaris = 127 (normalize_text resmi, tag_dev, jejak Levenshtein 109). Aturan silang: varian dipilih di fold PEMILIH (WER penuh terendah), lalu wajib lulus di
KEDUA fold: WER Δ ≤ −0,10 · sub-lain Δ < 0 · nonid+sisipan Δ < 0. Dua arah (pemilih C2 → uji C5; pemilih C5 → uji C2); LULUS hanya bila kedua arah lulus.
Pakai: 139_gerbang_w1.py <acuan.jsonl> nama=berkas [nama=berkas …]  (jsonl {id,hyp} keluaran 128)."""
import json, os, sys
ACUAN = sys.argv[1]; KAND = [a.split('=', 1) for a in sys.argv[2:]]
sys.argv = ['x']; exec(open(os.path.join(os.environ['LIT_DATA'], 'lomba-transkripsi/v2/analisis/127_dekomposisi_nonid.py')).read().split('HASIL = {}')[0])   # T, TAG, DEV, jejak, varian, baca
FOLD = {}
for C in ('2', '5'):
    for l in open(REPO / f'v2/data/dev_lipat_hanya{C}.jsonl', encoding='utf-8'): FOLD[json.loads(l)['id']] = 'C' + C
def hitung(H):
    """per fold: n kata ref, galat total, sub-lain, nonid+sisipan (= hilang + varian + sub-lain + sisipan? TIDAK: nonid+sisipan = galat kata non-id + sisipan, spt 132)."""
    out = {'C2': dict(n=0, e=0, sublain=0, nonid=0, sisip=0), 'C5': dict(n=0, e=0, sublain=0, nonid=0, sisip=0)}
    for i in DEV:
        c = out[FOLD[i]]; ref = T.normalize_text(DEV[i]['ref']).split(); hyp = T.normalize_text(H[i]).split()
        tg = TAG.get(i, []); lab = [t for _, t in tg] if len(tg) == len(ref) else [{w.lower(): t for w, t in tg}.get(w.lower(), 'unk') for w in ref]
        al, ins = jejak(hyp, ref); c['n'] += len(ref); c['sisip'] += ins; c['e'] += ins
        for j, h in al:
            salah = h is None or h != ref[j]; c['e'] += salah
            if lab[j] == 'id': continue
            if salah: c['nonid'] += 1
            if h is not None and h != ref[j] and not varian(ref[j], h): c['sublain'] += 1
    return out
A = hitung(baca(ACUAN)); R = {}
for nm, p in KAND:
    Kc = hitung(baca(p)); R[nm] = {}   # 29 Sep 00:1x: dulu bernama K → menimpa peta pasangan varian K milik 127 (exec) → Δsub kandidat ke-2 dst salah (+3,04 pada kontrol identitas)
    for F in ('C2', 'C5'):
        n = A[F]['n']; assert n == Kc[F]['n']
        R[nm][F] = dict(wer=100 * Kc[F]['e'] / n, d_wer=100 * (Kc[F]['e'] - A[F]['e']) / n, d_sub=100 * (Kc[F]['sublain'] - A[F]['sublain']) / n,
                        d_ns=100 * (Kc[F]['nonid'] + Kc[F]['sisip'] - A[F]['nonid'] - A[F]['sisip']) / n)
print(f'ACUAN {ACUAN.rsplit("/", 1)[-1]}: WER C2 {100*A["C2"]["e"]/A["C2"]["n"]:.2f} · C5 {100*A["C5"]["e"]/A["C5"]["n"]:.2f}')
print(f'{"varian":16s} | C2: WER  ΔWER  Δsub  Δn+s | C5: WER  ΔWER  Δsub  Δn+s')
for nm in R:
    r2, r5 = R[nm]['C2'], R[nm]['C5']
    print(f'{nm:16s} | {r2["wer"]:5.2f} {r2["d_wer"]:+.2f} {r2["d_sub"]:+.2f} {r2["d_ns"]:+.2f} | {r5["wer"]:5.2f} {r5["d_wer"]:+.2f} {r5["d_sub"]:+.2f} {r5["d_ns"]:+.2f}')
def lulus(nm, F): r = R[nm][F]; return r['d_wer'] <= -0.10 and r['d_sub'] < 0 and r['d_ns'] < 0
vonis = True
for pemilih, uji in (('C2', 'C5'), ('C5', 'C2')):
    best = min(R, key=lambda nm: R[nm][pemilih]['wer'])
    ok = lulus(best, pemilih) and lulus(best, uji); vonis &= ok
    print(f'SILANG pemilih {pemilih} → {best} (WER {R[best][pemilih]["wer"]:.2f}) · gerbang di {pemilih}: {"ok" if lulus(best, pemilih) else "GAGAL"} · di {uji}: {"ok" if lulus(best, uji) else "GAGAL"} → {"LULUS" if ok else "GAGAL"}')
print(f'VONIS-GERBANG-W1: {"LULUS" if vonis else "GAGAL"}')
