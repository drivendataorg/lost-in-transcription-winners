"""lib_segmen.py — potong audio PANJANG menjadi segmen ≤maks detik pada jeda paling sunyi (energi RMS bingkai 20 ms), untuk dekode per segmen.
Latar (8 Sep 2026, H4): model Qwen3-ASR kita rugi +6,4/+9,0/+10,8 poin WER pada klip 49/74/101 dtk vs klip ≤38 dtk (dev), bukan karena batas
token. Dev dipotong ≤30 dtk, jadi model tidak pernah belajar bentuk panjang. Obat tanpa latihan: dekode per segmen ≤maks dtk, gabung teksnya.
Klip ≤ maks+toleransi TIDAK disentuh (perilaku persis seperti sebelumnya → nol regresi di dev). Segmentasi hanya di DALAM satu klip (per-sampel independen).
Murni numpy, tanpa model VAD (tanpa dependensi baru di runtime resmi)."""
import numpy as np

def segmen(y, sr=16000, maks=28.0, toleransi=2.0, cari=6.0, bingkai=0.02, min_ekor=3.0):
    """y: float32 mono. Kembalikan list potongan (numpy view). Klip ≤ maks+toleransi → [y].
    Titik potong = tengah bingkai berenergi terendah dalam jendela [maks-cari, maks] dtk dari awal segmen berjalan.
    Ekor lebih pendek dari min_ekor dtk digabung ke segmen sebelumnya (jangan hasilkan potongan mini)."""
    n = len(y); batas = int((maks + toleransi) * sr)
    if n <= batas: return [y]
    fr = max(1, int(bingkai * sr)); segs = []; start = 0
    while n - start > batas:
        lo = start + int((maks - cari) * sr); hi = start + int(maks * sr)
        best = None; best_e = None
        for f in range(lo, hi - fr, fr):
            e = float(np.mean(np.square(y[f:f + fr], dtype=np.float32)))
            if best_e is None or e < best_e: best_e = e; best = f + fr // 2
        if best is None or best <= start: best = hi
        segs.append(y[start:best]); start = best
    ekor = y[start:]
    if segs and len(ekor) < int(min_ekor * sr): segs[-1] = np.concatenate([segs[-1], ekor])
    else: segs.append(ekor)
    return segs

if __name__ == '__main__':   # uji cepat: python lib_segmen.py <wav16k>
    import sys, soundfile as sf
    y, sr = sf.read(sys.argv[1], dtype='float32'); y = y.mean(axis=1) if y.ndim > 1 else y
    s = segmen(y, sr, maks=float(sys.argv[2]) if len(sys.argv) > 2 else 28.0)
    print('durasi', round(len(y) / sr, 2), '→', len(s), 'segmen:', [round(len(x) / sr, 2) for x in s], 'jumlah sampel cocok:', sum(len(x) for x in s) == len(y))
