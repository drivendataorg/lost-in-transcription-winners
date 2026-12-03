#!/usr/bin/env python3
"""43_saring_klip.py — saring klip TTS lewat transkripsi-balik (usul user 5 Sep: "mungkin kita perlu menyaring semua klipnya").
Masukan: nbest jsonl dari 40_nbest.py (greedy: beams 1) {id, ref, cands[{text}]} + manifest EXTRA (baris skema 11 kolom).
CER per klip = jarak edit karakter (teks dinormalkan resmi normalize_text) / panjang ref. Klip dgn CER > AMBANG (default 0,5)
atau hipotesis kosong DIBUANG (TTS salah baca / rusak); beda logat kecil (CER 0,1–0,3) LOLOS. Keluaran: manifest tersaring +
laporan sebaran (persentil, per persona bila ada di id, per kelas tidak diketahui di sini). Tanpa fallback senyap.
Pakai: 43_saring_klip.py --nbest X.jsonl --manifest E_train.jsonl --keluar E_train_saring.jsonl [--ambang 0.5] [--laporan L.json]"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib_teks import normalize_text

ap = argparse.ArgumentParser()
ap.add_argument('--nbest', required=True); ap.add_argument('--manifest', required=True); ap.add_argument('--keluar', required=True)
ap.add_argument('--ambang', type=float, default=0.35); ap.add_argument('--laporan', default=None)
ap.add_argument('--ekor', type=int, default=3, help='telinga user 5 Sep: kata tak jelas/asing di AKHIR kalimat → wajib ≥1 dari K kata terakhir ref muncul di 2K kata terakhir hipotesis; 0 = matikan')
# 12 Sep 2026: ambang WER + mode AND/OR, meniru resep juara 1 word-track "On Top of Pasketti"
# (configs/qwen_exp0{22,23,25,26}.yaml: wer_threshold 0,7 / 0,9 / null / dan exp026 menambah
# cer_threshold 0,5 dgn filter_mode "or"). Sebelum ini penyaring kita HANYA CER dan HANYA mode AND.
ap.add_argument('--ambang-wer', type=float, default=None, help='ambang WER kata; kosong = tidak dipakai')
ap.add_argument('--mode', choices=['and', 'or'], default='and', help='cara menggabungkan kriteria CER dan WER')
a = ap.parse_args()

def jarak(s, t):
    # Levenshtein karakter, O(len s × len t), cukup utk kalimat ≤400 karakter
    if s == t: return 0
    prev = list(range(len(t) + 1))
    for i, cs in enumerate(s, 1):
        cur = [i]
        for j, ct in enumerate(t, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (cs != ct)))
        prev = cur
    return prev[-1]

def jarak_kata(hs, ts):
    """Levenshtein atas DAFTAR kata = WER mentah (galat / jumlah kata ref). Bentuk sama dgn jarak() karakter."""
    if hs == ts: return 0
    prev = list(range(len(ts) + 1))
    for i, cs in enumerate(hs, 1):
        cur = [i]
        for j, ct in enumerate(ts, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (cs != ct)))
        prev = cur
    return prev[-1]

hyp = {}
for l in open(a.nbest, encoding='utf-8'):
    r = json.loads(l); c = r.get('cands') or []
    hyp[r['id']] = (c[0].get('text') or '') if c else ''
rows = [json.loads(l) for l in open(a.manifest, encoding='utf-8') if l.strip()]
assert rows, 'manifest kosong'
tanpa_hyp = [r['id'] for r in rows if r['id'] not in hyp]
assert not tanpa_hyp, f'{len(tanpa_hyp)} klip tanpa transkripsi (nbest belum tuntas?) mis. {tanpa_hyp[:3]}'
cer = {}; wer = {}; ekor_ok = {}
for r in rows:
    ref = normalize_text(r['ref']); h = normalize_text(hyp[r['id']])
    cer[r['id']] = 1.0 if not h else jarak(h, ref) / max(len(ref), 1)
    kref = ref.split(); khyp = h.split()
    wer[r['id']] = 1.0 if not khyp else jarak_kata(khyp, kref) / max(len(kref), 1)
    if a.ekor > 0:
        # kata TERAKHIR ref wajib terdengar di ekor hipotesis (2·K kata terakhir), toleransi ejaan dialek: jarak ≤1 (kata ≤5 huruf) / ≤2
        kr = ref.split(); kh = h.split()[-2 * a.ekor:]
        if not kr: ekor_ok[r['id']] = True
        else:
            akhir = kr[-1]; tol = 1 if len(akhir) <= 5 else 2
            ekor_ok[r['id']] = any(jarak(akhir, w) <= tol for w in kh)
    else: ekor_ok[r['id']] = True
def kriteria(r):
    """True bila lolos kriteria CER/WER. Tanpa --ambang-wer, ini PERSIS perilaku lama (CER saja)."""
    kc = cer[r['id']] <= a.ambang
    if a.ambang_wer is None: return kc
    kw = wer[r['id']] <= a.ambang_wer
    return (kc and kw) if a.mode == 'and' else (kc or kw)

lolos = lambda r: kriteria(r) and ekor_ok[r['id']]
keep = [r for r in rows if lolos(r)]
buang = [r for r in rows if not lolos(r)]
n_ekor = sum(1 for r in rows if kriteria(r) and not ekor_ok[r['id']])
with open(a.keluar, 'w', encoding='utf-8') as f:
    for r in keep: f.write(json.dumps(r, ensure_ascii=False) + '\n')
v = sorted(cer.values()); n = len(v)
vw = sorted(wer.values())
pct = lambda p: round(v[min(n - 1, int(p * n))], 3)
pctw = lambda p: round(vw[min(n - 1, int(p * n))], 3)
per_persona = {}
for r in rows:
    p = r['id'].rsplit('_p', 1)[-1] if '_p' in r['id'] else '?'
    d = per_persona.setdefault(p, {'n': 0, 'buang': 0, 'cer_sum': 0.0}); d['n'] += 1; d['cer_sum'] += cer[r['id']]; d['buang'] += (not lolos(r))
for p, d in per_persona.items(): d['cer_rerata'] = round(d['cer_sum'] / d['n'], 3); del d['cer_sum']
lap = {'n': n, 'lolos': len(keep), 'buang': len(buang), 'buang_karena_ekor': n_ekor, 'ambang': a.ambang, 'ekor': a.ekor,
       'ambang_wer': a.ambang_wer, 'mode': a.mode,
       'wer_persentil': {'p10': pctw(.1), 'p50': pctw(.5), 'p90': pctw(.9), 'p99': pctw(.99)}, 'wer_rerata': round(sum(vw) / n, 4),
       'cer_persentil': {'p10': pct(.1), 'p50': pct(.5), 'p90': pct(.9), 'p99': pct(.99)}, 'cer_rerata': round(sum(v) / n, 4),
       'per_persona': per_persona, 'contoh_buang': [{'id': r['id'], 'cer': round(cer[r['id']], 2), 'ref': r['ref'][:80], 'hyp': hyp[r['id']][:80]} for r in buang[:8]]}
print(json.dumps(lap, ensure_ascii=False, indent=1))
if a.laporan: json.dump(lap, open(a.laporan, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(f'SARING-KLIP lolos {len(keep)}/{n} (buang {len(buang)}, ambang CER {a.ambang}); CER p50 {pct(.5)} p90 {pct(.9)}', flush=True)
