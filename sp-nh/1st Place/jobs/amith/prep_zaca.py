"""30 Sep (v31, korpus Amith; lisensi lomba "MDC-Challenge-Nahuatl-License_Khafidin.docx" + kartu MDC cmls27zfd0043ma07mxvsz8zg:
CC-BY-ND-4.0, Forbidden Usage "NA"): Zacatlán-Tepetzintla ASR (nhi, format Common Voice Scripted Speech, FLAC) → parquet skema ds_campur
(text MENTAH ejaan Amith, audio_bytes FLAC int8 16k mono, language=nhi_Latn, split=train, corpus=zaca, audio_size) + ringkasan.json.
Teks TIDAK diubah di sini: pemetaan ejaan Amith → konvensi lomba dilakukan saat latih (latih_encoder.py, korpus 'zaca').
Pakai: prep_zaca.py <dir_ekstrak> <dir_keluar> [n_proses]"""
import csv, glob, io, json, os, subprocess, sys, time, unicodedata
from multiprocessing import Pool
import numpy as np, pyarrow as pa, pyarrow.dataset as pds, soundfile as sf
csv.field_size_limit(10**9)
def log(*a): print(time.strftime('[%H:%M:%S]'), *a, flush=True)

def wav16k(path):
    p = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-f', 's16le', '-ac', '1', '-ar', '16000', '-'], capture_output=True)
    if p.returncode != 0: return None
    return np.frombuffer(p.stdout, dtype=np.int16)

def olah(arg):
    f, t = arg
    a = wav16k(f)
    if a is None or len(a) < 8000: return None
    buf = io.BytesIO(); sf.write(buf, a, 16000, format='FLAC')
    return (t, np.frombuffer(buf.getvalue(), dtype=np.int8), len(a))

def main():
    d, keluar = sys.argv[1], sys.argv[2]; npr = int(sys.argv[3]) if len(sys.argv) > 3 else os.cpu_count(); batas = int(sys.argv[4]) if len(sys.argv) > 4 else 0   # batas>0 = SMOKE
    tsvs = sorted(glob.glob(f'{d}/**/*.tsv', recursive=True)); log('tsv:', [os.path.relpath(p, d) for p in tsvs])
    klip = {}
    for ext in ('flac', 'wav', 'mp3', 'ogg'):
        for p in glob.glob(f'{d}/**/*.{ext}', recursive=True): klip[os.path.basename(p)] = p
    log('audio', len(klip))
    rows, sumber = {}, {}
    for p in tsvs:
        rd = csv.DictReader(open(p, encoding='utf-8'), delimiter='\t', quoting=csv.QUOTE_NONE)
        kol = rd.fieldnames or []; log(os.path.basename(p), 'kolom', kol[:12])
        kp = next((k for k in ('path', 'audio_path', 'audio_filename', 'file', 'filename', 'audio') if k in kol), None)
        kt = next((k for k in ('sentence', 'transcript', 'transcription', 'text') if k in kol), None)
        if not kp or not kt: continue
        n = 0
        for r in rd:
            if r.get(kp) and r.get(kt) and os.path.basename(r[kp]) not in rows:
                rows[os.path.basename(r[kp])] = unicodedata.normalize('NFC', r[kt]).strip(); sumber[os.path.basename(r[kp])] = os.path.basename(p); n += 1
        log(os.path.basename(p), 'baris baru', n)
    assert rows, 'GAGAL-NYARING: tidak ada baris transkrip (kolom path/sentence tak ditemukan)'
    kerja = []; hilang = 0
    for k, t in rows.items():
        f = klip.get(k) or klip.get(os.path.splitext(k)[0] + '.flac')
        if not f: hilang += 1; continue
        if t: kerja.append((f, t))
    log('baris', len(rows), 'audio cocok', len(kerja), 'hilang', hilang)
    if batas: kerja = kerja[:batas]   # SMOKE; tanpa resume per baris: prep ±menit & diulang utuh (skip-done ada di level job lewat marker)
    assert hilang <= 0.02 * len(rows), f'GAGAL-NYARING: {hilang} dari {len(rows)} baris tanpa audio'
    tl, bl, sl = [], [], []; gagal = 0; t0 = time.time()
    with Pool(npr) as pool:
        for i, h in enumerate(pool.imap(olah, kerja, chunksize=16)):
            if h is None: gagal += 1; continue
            tl.append(h[0]); bl.append(h[1]); sl.append(h[2])
            if (i + 1) % 1000 == 0: log('DENYUT', i + 1, '/', len(kerja), f'{sum(sl) / 16000 / 3600:.2f} j', f'{time.time() - t0:.0f} s')
    assert gagal <= 0.02 * len(kerja), f'GAGAL-NYARING: {gagal} dari {len(kerja)} klip gagal didekode'
    n = len(tl); jam = sum(sl) / 16000 / 3600
    tab = pa.table({'text': pa.array(tl, pa.string()), 'audio_bytes': pa.array(bl, pa.list_(pa.int8())), 'language': pa.array(['nhi_Latn'] * n),
                    'split': pa.array(['train'] * n), 'corpus': pa.array(['zaca'] * n), 'audio_size': pa.array(sl, pa.int64())})
    pds.write_dataset(tab, f'{keluar}/version=0', format='parquet', partitioning=pds.partitioning(pa.schema([('corpus', pa.string()), ('split', pa.string()), ('language', pa.string())]), flavor='hive'),
                      existing_data_behavior='overwrite_or_ignore', max_rows_per_file=2000, max_rows_per_group=2000)
    dur = np.array(sl) / 16000
    ring = dict(korpus='zaca', klip=n, jam=round(jam, 3), gagal_dekode=gagal, tanpa_audio=hilang, dur_median=round(float(np.median(dur)), 2),
                dur_p10=round(float(np.percentile(dur, 10)), 2), dur_p90=round(float(np.percentile(dur, 90)), 2), kata=sum(len(t.split()) for t in tl),
                per_tsv={s: sum(1 for k in rows if sumber[k] == s) for s in set(sumber.values())})
    json.dump(ring, open(f'{keluar}/ringkasan_zaca.json', 'w'), ensure_ascii=False, indent=1); log('RINGKAS', ring)

if __name__ == '__main__': main()
