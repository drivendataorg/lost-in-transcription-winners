#!/usr/bin/env python3
"""SESUAIKAN audio sintetis agar distribusi akustiknya meniru DEVSET (perintah user 24 Sep: "perbaiki suaranya agar mirip devset, lalu latih ulang").
KATA TIDAK BERUBAH — hanya tempo, derau, kekerasan, kodek. HANYA statistik yang dicetak.
CARA (target dari DATA, bukan tebakan): tiap klip sintetis dipasangkan dgn SATU klip devset yang diundi (benih = nama klip) ⇒ target laju bicara, SNR dan
  RMS diambil BERSAMA dari klip itu (korelasi antarukuran devset terjaga). Langkah per klip:
  1. tempo + JEDA: atempo membuat waktu BERSUARA = target (porsi bersuara dev 0,62 vs sintetis 0,81), lalu kekurangan durasi disisipkan sbg jeda di celah
              senyap alami ⇒ laju bicara & porsi bersuara keduanya meniru klip dev pasangan (banding 24 Sep: laju 2,21 vs 2,85; jeda/10 dtk 3,1 vs 1,8).
  1b. kecerahan: rak treble 3 kHz {0,−3,−6,−9} dB terdekat ke sentroid klip dev pasangan. F0 persona TIDAK disamakan (dev = 2 penutur saja; set uji = banyak pasangan).
  2. derau  : derau PINK (spektrum 1/f, benih per klip) ditambahkan sehingga ukuran 'snr' (persentil energi bingkai 95 − 10, dB; sama dgn banding_akustik)
              ≈ snr klip devset target (dicari bertahap 4×).
  3. keras  : diskalakan ke RMS dBFS klip devset target.
  4. kodek  : rantai nota suara WhatsApp devset (DOKCEK jobs/syn_es/buat_kodek.py, diukur 23 Sep): wav 16k → Opus 24k VoIP → mp3 64k 48 kHz → wav 16k mono.
GERBANG = gerbang_mirip.py (pra-daftar jurnal 24 Sep 07:40): p50 dlm toleransi devset — dur ±15 %, laju ±0,25, bersuara ±0,06, jeda/10 dtk ±30 %,
  rms ±3 dB, snr ±4 dB; spektral/F0 = INFO (terikat penutur; dev = 2 penutur).
Pakai: sesuaikan_audio.py <dir_wav_dev> <dev_meta.tsv> <manifest_sintetis.jsonl> <dir_keluar> <manifest_keluar.jsonl> [--jobs N]
RESUME/skip-done per klip. DENYUT tiap 200 klip."""
import csv, json, multiprocessing as mp, os, subprocess, sys, time, zlib
import numpy as np, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import banding_akustik as B

dw, dm, sm, dk, mk = sys.argv[1:6]
JOBS = int(sys.argv[sys.argv.index('--jobs') + 1]) if '--jobs' in sys.argv else max(1, (os.cpu_count() or 4) - 1)
# 24 Sep (hard mining 0745hs: Omni v9 membaca sintetis tersesuai median 2,9 vs devset 7,9 ⇒ sintetis TERLALU MUDAH walau statistik akustik cocok).
#   KESULITAN (env, bawaan 0 = perilaku lama persis): gema ruangan (RIR sintetis, RT60 ~ 0,05 + U(0,1–0,35)·K dtk) + suara latar MANUSIA (1–2 klip sintetis lain,
#   SNR latar U(8,20) − 3·(K−1) dB) disisipkan SEBELUM derau/kekerasan/kodek (urutan fisik: ruang → mikrofon → kodek). K dikalibrasi ke WER Omni devset.
KESULITAN = float(os.environ.get('KESULITAN', '0'))
# 24 Sep (0800ks: K=1 median 9,4 tapi p90 120 ⇒ latar manusia 8–20 dB ikut ditranskripsi; devset SNR 35 dB) ⇒ kenop TERPISAH, bawaan = rumus lama persis:
#   KES_GEMA (kekuatan gema, bawaan sama dgn KESULITAN, nilai 0 berarti tanpa gema) · KES_LATAR ('lo,hi' dB SNR latar seragam, nilai '0' berarti tanpa latar, tak diset berarti rumus lama)
KES_GEMA = float(os.environ.get('KES_GEMA', KESULITAN))
KES_LATAR = os.environ.get('KES_LATAR')
POOL_LATAR = [l.strip() for l in open(os.environ['LATAR_LIST'])] if os.environ.get('LATAR_LIST') else []


def fftconv(x, h):
    n = 1 << int(np.ceil(np.log2(len(x) + len(h))))
    return np.fft.irfft(np.fft.rfft(x, n) * np.fft.rfft(h, n), n)[:len(x)].astype(np.float32)


def perberat(y, rng, sr=16000):
    """Gema + suara latar manusia, kekuatan KESULITAN. Deterministik per klip (rng benih klip)."""
    K = KESULITAN; G = KES_GEMA
    rms = lambda z: float(np.sqrt((z ** 2).mean()) + 1e-9)
    if G > 0:
        rt60 = 0.05 + rng.uniform(0.10, 0.35) * G
        t = np.arange(int(rt60 * 1.2 * sr)) / sr
        ir = (rng.standard_normal(len(t)) * np.exp(-6.9 * t / rt60)).astype(np.float32); ir[0] = 0.0
        rev = fftconv(y, ir); drr = rng.uniform(0, 10) / max(G, 0.5)      # rasio langsung/gema (dB): G besar ⇒ lebih bergema
        y = y + rev * (rms(y) / rms(rev)) * 10 ** (-drr / 20)
    if POOL_LATAR and KES_LATAR != '0':
        lat = np.zeros_like(y)
        for _ in range(int(rng.integers(1, 3))):
            z, zsr = sf.read(POOL_LATAR[int(rng.integers(len(POOL_LATAR)))], dtype='float32')
            if z.ndim > 1: z = z.mean(axis=1)
            if len(z) < len(y): z = np.tile(z, int(np.ceil(len(y) / max(len(z), 1))))
            o = int(rng.integers(0, max(1, len(z) - len(y) + 1))); lat += z[o:o + len(y)]
        snr_l = rng.uniform(8, 20) - 3 * (K - 1) if KES_LATAR is None else rng.uniform(*map(float, KES_LATAR.split(',')))
        y = y + lat * (rms(y) / rms(lat)) * 10 ** (-snr_l / 20)
    return y
os.makedirs(dk, exist_ok=True)
REF = {os.path.splitext(r['audio_filename'])[0]: r['transcript'] for r in csv.DictReader(open(dm, encoding='utf-8'), delimiter='\t')}
DEV = [B.fitur(os.path.join(dw, k + '.wav'), t) for k, t in sorted(REF.items()) if os.path.exists(os.path.join(dw, k + '.wav'))]
assert len(DEV) >= 150, len(DEV)


def ff(cmd):
    p = subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y'] + cmd, capture_output=True)
    if p.returncode != 0: raise RuntimeError((p.stderr or b'').decode(errors='replace')[-160:])


def snr_ukur(y, sr=16000):
    hop = int(0.025 * sr); fr = y[:len(y) // hop * hop].reshape(-1, hop)
    e = 10 * np.log10((fr ** 2).mean(axis=1) + 1e-10)
    return float(np.percentile(e, 95) - np.percentile(e, 10))


def pink(n, rng):
    X = np.fft.rfft(rng.standard_normal(n)); f = np.arange(len(X)); f[0] = 1
    y = np.fft.irfft(X / np.sqrt(f), n); return (y / (np.sqrt((y ** 2).mean()) + 1e-12)).astype(np.float32)


def satu(r):
    nama = os.path.splitext(os.path.basename(r['audio']))[0]
    dst = os.path.join(dk, nama + '_dev.wav')
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return dict(r, audio=dst, duration=round(sf.info(dst).frames / 16000, 2), tag='syn_llm_sesuai'), 'lewat'
    rng = np.random.default_rng(zlib.crc32(nama.encode()))
    tgt = DEV[int(rng.integers(len(DEV)))]
    y, sr = sf.read(r['audio'], dtype='float32'); assert sr == 16000
    W = len(B.kata(r['ref'])); hop = 400
    def bersuara(z):
        fr = z[:len(z) // hop * hop].reshape(-1, hop); e = 10 * np.log10((fr ** 2).mean(axis=1) + 1e-10)
        return e > np.percentile(e, 10) + 15
    V = bersuara(y).sum() * hop / sr                       # detik bersuara sintetis
    D_t = W / max(tgt['laju'], 0.5); V_t = tgt['bersuara'] * D_t   # target total & bersuara (klip dev pasangan)
    fak = float(np.clip(V / max(V_t, 1e-6), 0.60, 1.10))    # tempo: bagian bersuara → V_t
    t1 = dst + '.t.wav'
    ff(['-i', r['audio'], '-filter:a', f'atempo={fak:.4f}', '-ar', '16000', '-ac', '1', t1])
    y, _ = sf.read(t1, dtype='float32'); os.remove(t1)
    # SISIP JEDA: kekurangan durasi (D_t − durasi kini) dibagi ke celah senyap alami (≥ 60 ms), acak tapi deterministik (benih klip)
    kurang = D_t - len(y) / sr
    if kurang > 0.1:
        vo = bersuara(y); idx = np.where(~vo)[0]; celah = []
        if len(idx):
            mulai = idx[0]; prev = idx[0]
            for k in list(idx[1:]) + [None]:
                if k is None or k != prev + 1:
                    if prev - mulai + 1 >= 3 and mulai > 0 and prev < len(vo) - 1: celah.append((mulai + prev) // 2)
                    if k is not None: mulai = k
                if k is not None: prev = k
        if celah:
            w = rng.dirichlet(np.ones(len(celah))); tambah = (w * kurang * sr).astype(int)
            potong = []; last = 0
            for c, n_ in sorted(zip(celah, tambah)):
                pos = c * hop; potong += [y[last:pos], np.zeros(n_, np.float32)]; last = pos
            y = np.concatenate(potong + [y[last:]])
    # KECERAHAN: rak treble 3 kHz dipilih {0,−3,−6,−9} dB → sentroid terdekat ke klip dev pasangan (dibatasi; F0 persona TIDAK disamakan)
    t3 = dst + '.e.wav'; sf.write(t3, y.astype(np.float32), 16000); best = (1e9, y)
    for g in (0, -3, -6, -9):
        if g == 0: z = y
        else:
            t4 = dst + f'.e{-g}.wav'; ff(['-i', t3, '-af', f'treble=g={g}:f=3000', '-ar', '16000', t4]); z, _ = sf.read(t4, dtype='float32'); os.remove(t4)
        hopz = 400; frz = z[:len(z) // hopz * hopz].reshape(-1, hopz); sp = np.abs(np.fft.rfft(frz * np.hanning(hopz), axis=1)) ** 2
        fz = np.fft.rfftfreq(hopz, 1 / 16000); c = float(((sp * fz).sum(axis=1) / (sp.sum(axis=1) + 1e-12)).mean())
        if abs(c - tgt['sentroid']) < best[0]: best = (abs(c - tgt['sentroid']), z)
    os.remove(t3); y = best[1]
    if KESULITAN > 0: y = perberat(y, rng)
    y = y / (np.abs(y).max() + 1e-9) * 0.5
    n = pink(len(y), rng); lo, hi = -80.0, 0.0            # cari tingkat derau (dB relatif) → snr ≈ target (4 iterasi bagi-dua)
    for _ in 4 * [0]:
        mid = (lo + hi) / 2; s = snr_ukur(y + n * 10 ** (mid / 20) * np.sqrt((y ** 2).mean()))
        if s > tgt['snr']: lo = mid
        else: hi = mid
    y = y + n * 10 ** (((lo + hi) / 2) / 20) * np.sqrt((y ** 2).mean())
    y = y * 10 ** ((tgt['rms'] - 10 * np.log10((y ** 2).mean() + 1e-10)) / 20)
    pk = np.abs(y).max()
    if pk > 0.99: y = y / pk * 0.99                        # cegah clipping (catat lewat banding: rms bisa sedikit di bawah target)
    t2 = dst + '.m.wav'; sf.write(t2, y.astype(np.float32), 16000)
    ff(['-i', t2, '-c:a', 'libopus', '-b:a', '24k', '-ar', '16000', '-ac', '1', '-application', 'voip', dst + '.opus'])
    ff(['-i', dst + '.opus', '-c:a', 'libmp3lame', '-b:a', '64k', '-ar', '48000', '-ac', '1', dst + '.mp3'])
    ff(['-i', dst + '.mp3', '-ac', '1', '-ar', '16000', '-sample_fmt', 's16', dst])
    for t in (t2, dst + '.opus', dst + '.mp3'): os.remove(t)
    d = sf.info(dst).frames / 16000
    assert d > 0.5, dst
    return dict(r, audio=dst, duration=round(d, 2), tag='syn_llm_sesuai' + (f'_k{KESULITAN:g}' if KESULITAN > 0 else '')), 'buat'


if __name__ == '__main__':
    rows = [json.loads(l) for l in open(sm, encoding='utf-8') if l.strip()]
    t0 = time.time(); out = []; n = {'buat': 0, 'lewat': 0}
    with mp.Pool(JOBS) as pool:
        for i, (row, st) in enumerate(pool.imap(satu, rows, chunksize=4)):
            out.append(row); n[st] += 1
            if i % 200 == 199: print(f'  DENYUT sesuai {i+1}/{len(rows)} · {time.time()-t0:.0f} dtk', flush=True)
    tmp = mk + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        for r in out: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    os.replace(tmp, mk)
    jam = sum(r['duration'] for r in out) / 3600
    print(f'SELESAI n={len(out)} · buat {n["buat"]} · lewat {n["lewat"]} · {jam:.2f} jam · {time.time()-t0:.0f} dtk → {mk}')
