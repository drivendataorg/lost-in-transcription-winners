#!/usr/bin/env python3
"""c4_podcast.py — siapkan dua korpus podcast MDC (Hari Minggoean + Homostoria) sbg sumber latih ASLI.

KENAPA: audit 10 Sep menamai plafon kita = DATA, khususnya "nol jam percakapan Jawa-Tengah sedomain".
Kedua podcast ini = 23,6 jam ujaran SPONTAN penutur beraksen Jawa (bukan bacaan seperti cv_id),
keduanya CC-BY-SA-4.0 di MDC (bukan NC → lolos syarat MPL), task resmi "ASR" → memang diperuntukkan latih.
  podcast_minggoean : 6.377 segmen · 12,26 jam · id 5.051 / campur 1.175 / jv 151 · satu penutur
  podcast_homostoria: 5.163 segmen · 11,30 jam · id 4.566 / campur  482 / jv 115 · transkrip diperiksa linguis
TEMUAN 12 Sep: transkrip ada di EKOR arsip (Transcript_*.tsv). Sesi 5 Sep memeriksa KEPALA arsip lalu
menyimpulkan "tanpa transkrip → pseudo-label"; itu keliru, jadi data ini belum pernah dipakai berlabel.

Keluaran (format EXTRA yang diminta t0_varian0.sh): <out>/wav/*.wav + <out>/manifest.jsonl.
Pakai: c4_podcast.py --tarA <minggoean.tar.gz> --tarB <homostoria.tar.gz> --out <dir> [--min 0.5 --maks 20]
"""
import argparse, json, os, random, re, subprocess, tarfile

JV = {"ora", "iki", "kui", "kuwi", "opo", "sing", "wis", "wes", "nek", "ono", "ana", "iso", "karo", "aku",
      "kowe", "dewe", "dhewe", "ngono", "ki", "piye", "kepiye", "mari", "lah", "ta", "kok", "arep", "mau",
      "sak", "duwe", "gak", "nggak", "sesuk", "wingi", "saiki", "mrene", "mrono", "endi", "pira", "piro",
      "sopo", "sapa", "keno", "kudu", "ae", "wae", "kon", "tak", "mbak", "mas", "pak", "bu", "yo", "ngene",
      "kabeh", "wong"}


def kelas(t):
    w = [x.lower().strip('.,!?";:') for x in re.findall(r"[\w'-]+", t)]
    if not w:
        return 'id'
    f = sum(1 for x in w if x in JV) / len(w)
    return 'jv' if f >= 0.30 else ('id' if f <= 0.12 else 'campur')


def detik(x):
    q = [int(v) for v in x.split(':')]
    return q[0] * 3600 + q[1] * 60 + q[2] if len(q) == 3 else q[0] * 60 + q[1]


def baca_tsv(p):
    rows = []
    with open(p, encoding='utf-8', errors='replace') as f:
        for i, ln in enumerate(f):
            if i == 0:
                continue
            c = ln.rstrip('\n').split('\t')
            if len(c) < 4:
                continue
            try:
                a, b = detik(c[1]), detik(c[2])
            except Exception:
                continue
            if b > a:
                rows.append((c[0].strip(), a, b, c[3].strip()))
    return rows


def potong(mp3, a, b, keluar):
    return subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-ss', str(a), '-to', str(b),
                           '-i', mp3, '-ar', '16000', '-ac', '1', '-c:a', 'pcm_s16le', keluar],
                          capture_output=True).returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tarA', required=True); ap.add_argument('--tarB', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--min', type=float, default=0.5)
    ap.add_argument('--maks', type=float, default=20.0)
    a = ap.parse_args()
    wav = os.path.join(a.out, 'wav'); os.makedirs(wav, exist_ok=True)
    tmp = '/tmp/_pdc'; os.makedirs(tmp, exist_ok=True)
    # RESUME (skip-done): id yang sudah ada di manifest dilewati → relaunch MELANJUTKAN.
    sudah = set()
    mpath = os.path.join(a.out, 'manifest.jsonl')
    if os.path.exists(mpath):
        sudah = {json.loads(l)['id'] for l in open(mpath, encoding='utf-8') if l.strip()}
        print(f'RESUME: {len(sudah)} sudah ada', flush=True)
    total = {'ok': 0, 'pendek': 0, 'gagal': 0}
    for tag, tar in (('min', a.tarA), ('hom', a.tarB)):
        with tarfile.open(tar, 'r:gz') as t:
            t.extractall(f'{tmp}/{tag}')
        root = f'{tmp}/{tag}'
        tsv = None
        for r, _, fs in os.walk(root):
            for f in fs:
                if f.lower().endswith('.tsv'):
                    tsv = os.path.join(r, f)
        assert tsv, f'TSV tidak ada di {tar}'
        rows = baca_tsv(tsv)
        print(f'{tag}: {len(rows)} segmen dari {os.path.basename(tsv)}', flush=True)
        mp3map = {}
        for r, _, fs in os.walk(root):
            for f in fs:
                if f.lower().endswith('.mp3'):
                    mp3map[os.path.splitext(f)[0]] = os.path.join(r, f)
        rnd = random.Random(20260912)
        for k, (nm, s, e, teks) in enumerate(rows):
            cid = f'pdc_{tag}_{k:05d}'
            if cid in sudah:
                continue
            d = e - s
            if not (a.min <= d <= a.maks):
                total['pendek'] += 1; continue
            src = mp3map.get(nm)
            if not src:
                total['gagal'] += 1; continue
            dst = os.path.join(wav, f'{cid}.wav')
            if not potong(src, round(s, 2), round(e, 2), dst) or os.path.getsize(dst) < 4000:
                total['gagal'] += 1; continue
            with open(mpath, 'a', encoding='utf-8') as f:
                f.write(json.dumps({'id': cid, 'sumber': 'podcast', 'audio': f'wav/{cid}.wav',
                                    'text_raw': teks, 'tag': kelas(teks)}, ensure_ascii=False) + '\n')
            total['ok'] += 1
            if total['ok'] % 1000 == 0:
                print(f'DENYUT podcast {total["ok"]} klip', flush=True)
        del rnd
    n = sum(1 for _ in open(mpath, encoding='utf-8')) if os.path.exists(mpath) else 0
    print(f'SELESAI podcast jadi {n} klip · dilewati(durasi) {total["pendek"]} · gagal {total["gagal"]}', flush=True)
    assert n >= 5000, f'hanya {n} klip — terlalu sedikit'
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
