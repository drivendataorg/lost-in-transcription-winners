#!/usr/bin/env python3
"""BANDING AKUSTIK devset vs sintetis (perintah user 24 Sep: "cek sintesis apakah mirip devset"). HANYA statistik — tak pernah isi transkrip/audio.
Teks sudah diukur (nilai_teks: 7/7). Di sini AUDIO + kosakata, per klip lalu diringkas p10/p50/p90:
  durasi · laju kata/dtk (kata rujukan / durasi) · porsi bersuara (bingkai 25 ms di atas lantai energi+15 dB) · jeda ≥300 ms per 10 dtk ·
  RMS dBFS · SNR taksiran (persentil energi 95 vs 10, dB) · rolloff spektral 95 % (Hz; jejak kodek/ponsel) · sentroid spektral (Hz) ·
  F0 median (autokorelasi, Hz) · kosakata: porsi TIPE kata devset yang muncul di teks sintetis + porsi TOKEN devset tercakup.
Pakai: banding_akustik.py <dir_wav_dev> <dev_meta.tsv> <manifest_sintetis.jsonl> [maks_sintetis]
DENYUT tiap 200 klip. RESUME tidak perlu (±2–4 mnt)."""
import csv, json, os, re, sys, time
import numpy as np, soundfile as sf
t0 = time.time()
KUNCI = ('dur', 'laju', 'bersuara', 'jeda10', 'rms', 'snr', 'rolloff', 'sentroid', 'f0')


def kata(t):
    return [w for w in re.sub(r"[^A-Za-zÁÉÍÓÚÜÑáéíóúüñ' ]", ' ', t).lower().split() if w]


def fitur(p, teks):
    y, sr = sf.read(p, dtype='float32')
    if y.ndim > 1: y = y.mean(axis=1)
    d = len(y) / sr; hop = int(0.025 * sr)
    fr = y[:len(y) // hop * hop].reshape(-1, hop)
    e = 10 * np.log10((fr ** 2).mean(axis=1) + 1e-10)
    lantai = np.percentile(e, 10); vo = e > lantai + 15
    # jeda: run bingkai tak bersuara ≥ 12 (300 ms) di dalam ucapan
    idx = np.where(vo)[0]; jeda = 0
    if len(idx) > 1:
        g = np.diff(idx) - 1; jeda = int((g >= 12).sum())
    spec = np.abs(np.fft.rfft(fr * np.hanning(hop), axis=1)) ** 2; f = np.fft.rfftfreq(hop, 1 / sr)
    sv = spec[vo] if vo.sum() > 5 else spec
    tot = sv.sum(axis=1, keepdims=True) + 1e-12; cs = np.cumsum(sv, axis=1) / tot
    roll = f[np.argmax(cs >= 0.95, axis=1)].mean(); cent = ((sv * f).sum(axis=1) / tot[:, 0]).mean()
    # F0: autokorelasi bingkai bersuara 40 ms, 70–400 Hz
    f0s = []; w = int(0.04 * sr)
    for k in np.where(vo)[0][::4][:200]:
        s = y[k * hop:k * hop + w]
        if len(s) < w: continue
        s = s - s.mean(); ac = np.correlate(s, s, 'full')[w - 1:]
        lo, hi = int(sr / 400), int(sr / 70)
        if ac[0] <= 0 or hi >= len(ac): continue
        j = lo + int(np.argmax(ac[lo:hi]))
        if ac[j] / ac[0] > 0.4: f0s.append(sr / j)
    return dict(dur=d, laju=len(kata(teks)) / max(d, 1e-6), bersuara=float(vo.mean()), jeda10=10 * jeda / max(d, 1e-6),
                rms=float(10 * np.log10((y ** 2).mean() + 1e-10)), snr=float(np.percentile(e, 95) - np.percentile(e, 10)),
                rolloff=float(roll), sentroid=float(cent), f0=float(np.median(f0s)) if f0s else np.nan, sr=sr)


def main():
    dw, dm, sm = sys.argv[1:4]; MAKS = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    REF = {os.path.splitext(r['audio_filename'])[0]: r['transcript'] for r in csv.DictReader(open(dm, encoding='utf-8'), delimiter='\t')}
    DEV = []
    for k, t in REF.items():
        p = os.path.join(dw, k + '.wav')
        if os.path.exists(p): DEV.append(fitur(p, t))
    rows = [json.loads(l) for l in open(sm, encoding='utf-8') if l.strip()]
    if MAKS: rows = rows[::max(1, len(rows) // MAKS)]
    SYN = []
    for i, r in enumerate(rows):
        SYN.append(fitur(r['audio'], r['ref']))
        if i % 200 == 199: print(f'  DENYUT sintetis {i+1}/{len(rows)} · {time.time()-t0:.0f} dtk', flush=True)
    print(f'klip dev {len(DEV)} · sintetis {len(SYN)} · sr dev {sorted({x["sr"] for x in DEV})} · sr sin {sorted({x["sr"] for x in SYN})}')
    print(f'{"ukuran":22s} {"DEV p10/p50/p90":>26s}   {"SINTETIS p10/p50/p90":>26s}   rasio p50')
    for k, sat in (('dur', 'dtk'), ('laju', 'kata/dtk'), ('bersuara', 'porsi'), ('jeda10', '/10 dtk'), ('rms', 'dBFS'), ('snr', 'dB'),
                   ('rolloff', 'Hz'), ('sentroid', 'Hz'), ('f0', 'Hz')):
        a = np.array([x[k] for x in DEV], dtype=float); b = np.array([x[k] for x in SYN], dtype=float)
        a, b = a[~np.isnan(a)], b[~np.isnan(b)]
        qa, qb = np.percentile(a, [10, 50, 90]), np.percentile(b, [10, 50, 90])
        print(f'{k + " (" + sat + ")":22s} {qa[0]:8.2f}/{qa[1]:8.2f}/{qa[2]:8.2f}   {qb[0]:8.2f}/{qb[1]:8.2f}/{qb[2]:8.2f}   {qb[1] / qa[1] if qa[1] else float("nan"):6.2f}')
    # kosakata
    vd = {}; [vd.__setitem__(w, vd.get(w, 0) + 1) for t in REF.values() for w in kata(t)]
    vs = set(w for r in rows for w in kata(r['ref']))
    tipe = sum(1 for w in vd if w in vs) / len(vd); tok = sum(c for w, c in vd.items() if w in vs) / sum(vd.values())
    print(f'kosakata: tipe devset {len(vd)} · tercakup di sintetis {100*tipe:.1f} % tipe · {100*tok:.1f} % token · tipe sintetis {len(vs)}')
    print(f'SELESAI n={len(DEV)+len(SYN)} · {time.time()-t0:.0f} dtk')


if __name__ == '__main__':
    main()
