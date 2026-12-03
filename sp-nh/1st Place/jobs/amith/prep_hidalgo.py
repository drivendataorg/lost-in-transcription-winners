"""1 Okt 2026 (v33, sesi jv; lisensi lomba Amith "MDC-Challenge-Nahuatl-License_Khafidin.docx", transkripsi dikirim Amith 1 Okt ±06:0x WIB):
Western Hidalgo / Huasteca Barat (nhw) — transkripsi Transcriber (.trs) + audio wav (zip server Amith, arsip B2 lomba/nah/eks/amith/hidalgo/)
→ parquet skema ds_campur (text MENTAH ejaan Amith, audio_bytes FLAC int8 16k mono, language=nhw_Latn, split=train, corpus=hidalgo, audio_size) + ringkasan.
Segmen = teks di antara dua <Sync> dalam satu <Turn>; Turn bertumpuk (speaker berisi spasi, <Who>) DILEWATI; segmen bersebelahan digabung s/d ≤ MAKS dtk.
Audio: wav penuh → ffmpeg 16 kHz mono (dua kanal dicampur = kondisi pesan suara tes) → potong per segmen. Pasangan trs↔wav lewat UID (yyyy-mm-dd-x) di nama berkas.
Teks TIDAK diubah di sini: pemetaan ejaan Amith → konvensi lomba saat latih (latih_encoder.amith_ke_lomba, korpus 'hidalgo').
Pakai: prep_hidalgo.py <trs.zip> <dir_wav> <dir_keluar> [n_proses] [batas_berkas_SMOKE]"""
import glob, io, json, os, re, subprocess, sys, time, unicodedata, zipfile
import xml.etree.ElementTree as ET
from multiprocessing import Pool
import numpy as np, pyarrow as pa, pyarrow.dataset as pds, soundfile as sf
MAKS, MIN, CELAH = 20.0, 1.5, 0.35
def log(*a): print(time.strftime('[%H:%M:%S]'), *a, flush=True)
def uid(n): m = re.search(r'(\d{4}-\d{2}-\d{2}-[a-z])', n); return m.group(1) if m else None

def segmen(xml_bytes):
    root = ET.fromstring(xml_bytes); out = []; lewat = 0
    for turn in root.iter('Turn'):
        spk = (turn.get('speaker') or '').strip(); t_end = float(turn.get('endTime'))
        if ' ' in spk or turn.find('Who') is not None: lewat += 1; continue
        cur_t, buf = None, []
        def tutup(t1):
            txt = unicodedata.normalize('NFC', ' '.join(''.join(buf).split())).strip()
            if cur_t is not None and txt and t1 > cur_t: out.append([cur_t, t1, txt])
        if turn.text and turn.text.strip(): buf.append(turn.text); cur_t = float(turn.get('startTime'))
        for ch in turn:
            if ch.tag == 'Sync':
                t = float(ch.get('time')); tutup(t); cur_t, buf = t, []
            if ch.tail: buf.append(ch.tail)
        tutup(t_end)
    gab = []
    for s in out:   # gabung segmen bersebelahan (celah kecil) selama total ≤ MAKS
        if gab and s[0] - gab[-1][1] <= CELAH and s[1] - gab[-1][0] <= MAKS: gab[-1][1] = s[1]; gab[-1][2] += ' ' + s[2]
        else: gab.append(list(s))
    return [g for g in gab if MIN <= g[1] - g[0] <= 30.0 and len(g[2].split()) >= 2], lewat

def olah(arg):
    wav, segs = arg
    p = subprocess.run(['ffmpeg', '-v', 'error', '-i', wav, '-f', 's16le', '-ac', '1', '-ar', '16000', '-'], capture_output=True)
    if p.returncode != 0: return ('GAGAL', wav, [])
    a = np.frombuffer(p.stdout, dtype=np.int16); res = []
    for t0, t1, txt in segs:
        x = a[int(t0 * 16000):int(t1 * 16000)]
        if len(x) < 8000: continue
        buf = io.BytesIO(); sf.write(buf, x, 16000, format='FLAC'); res.append((txt, np.frombuffer(buf.getvalue(), dtype=np.int8), len(x)))
    return ('OK', wav, res)

def main():
    trsz, dwav, keluar = sys.argv[1], sys.argv[2], sys.argv[3]; npr = int(sys.argv[4]) if len(sys.argv) > 4 else os.cpu_count(); batas = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    wavs = {uid(os.path.basename(p)): p for p in glob.glob(f'{dwav}/**/*.wav', recursive=True)}; log('wav', len(wavs))
    z = zipfile.ZipFile(trsz); kerja = []; tanpa = []; nseg = 0; nlewat = 0
    for n in sorted(z.namelist()):
        if not n.endswith('.trs'): continue
        u = uid(n); segs, lw = segmen(z.read(n)); nlewat += lw
        if u not in wavs: tanpa.append(n); continue
        kerja.append((wavs[u], segs)); nseg += len(segs)
    log('trs', len(kerja) + len(tanpa), 'cocok wav', len(kerja), 'tanpa wav', tanpa, 'segmen', nseg, 'turn bertumpuk dilewati', nlewat)
    assert not tanpa, f'GAGAL-NYARING: trs tanpa wav {tanpa}'
    if batas: kerja = kerja[:batas]
    tl, bl, sl = [], [], []; gagal = []; t0 = time.time()
    with Pool(npr) as pool:
        for i, (st, w, res) in enumerate(pool.imap_unordered(olah, kerja)):
            if st != 'OK': gagal.append(w); continue
            for txt, b, s in res: tl.append(txt); bl.append(b); sl.append(s)
            log('DENYUT', i + 1, '/', len(kerja), f'{sum(sl) / 16000 / 3600:.2f} j', f'{time.time() - t0:.0f} s')
    assert not gagal, f'GAGAL-NYARING: dekode gagal {gagal}'
    n = len(tl); jam = sum(sl) / 16000 / 3600; assert n > 0, 'GAGAL-NYARING: 0 segmen'
    tab = pa.table({'text': pa.array(tl, pa.string()), 'audio_bytes': pa.array(bl, pa.list_(pa.int8())), 'language': pa.array(['nhw_Latn'] * n),
                    'split': pa.array(['train'] * n), 'corpus': pa.array(['hidalgo'] * n), 'audio_size': pa.array(sl, pa.int64())})
    pds.write_dataset(tab, f'{keluar}/version=0', format='parquet', partitioning=pds.partitioning(pa.schema([('corpus', pa.string()), ('split', pa.string()), ('language', pa.string())]), flavor='hive'),
                      existing_data_behavior='overwrite_or_ignore', max_rows_per_file=2000, max_rows_per_group=2000)
    dur = np.array(sl) / 16000
    ring = dict(korpus='hidalgo', rekaman=len(kerja), klip=n, jam=round(jam, 3), turn_bertumpuk_dilewati=nlewat, dur_median=round(float(np.median(dur)), 2),
                dur_p10=round(float(np.percentile(dur, 10)), 2), dur_p90=round(float(np.percentile(dur, 90)), 2), kata=sum(len(t.split()) for t in tl))
    json.dump(ring, open(f'{keluar}/ringkasan_hidalgo.json', 'w'), ensure_ascii=False, indent=1); log('RINGKAS', ring)

if __name__ == '__main__': main()
