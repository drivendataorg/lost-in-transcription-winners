#!/usr/bin/env python3
"""40_collage.py — SPEECH COLLAGE dari segmen Jember: rangkai frasa Jawa + frasa Indonesia ASLI jadi ujaran
campur kode baru. Tuas yang disetujui user 8 Sep 2026, belum pernah dibangun.

KENAPA DARI JEMBER SENDIRI (bukan CV-id/TTS):
  (1) Sumbernya DATA LOMBA → kepatuhan bersih, tanpa pertanyaan lisensi data eksternal.
  (2) Aksennya PERSIS domain uji (Jawa Timur), sedangkan CV-id beraksen lain.
  (3) Segmentasinya sudah ada: TSV 6.678 segmen ber-penanda-waktu, terbagi 922 Jawa / 1.978 Indonesia / 3.508 campur.
Yang diciptakan: ADJACENCY yang belum pernah ada — frasa Jawa dari satu sesi bersebelahan dgn frasa Indonesia
dari sesi lain, jadi model melihat peralihan bahasa di dalam satu ujaran, bukan antar klip.

BATAS YANG KUUAKUI: ini sambungan TINGKAT FRASA, bukan tingkat kata seperti arXiv 2309.15674 (yang butuh penjajar).
Kalau gerbang t0 gagal, JANGAN lanjut ke tingkat kata tanpa bukti baru.

Pakai: 40_collage.py --tsv <jember.tsv> --mp3dir <dir> --out <dir> --n 12000 [--seed 20260912]
       [--mode campur|sesi]  (campur = antar-sesi, default lama; sesi = satu sesi perekaman, penutur sama)
Keluaran: <out>/wav/*.wav (16 kHz mono) + <out>/manifest.jsonl. Gagal = exit != 0.
"""
import argparse, collections, json, os, random, re, subprocess, sys

JV = {"ora","iki","kui","kuwi","opo","sing","wis","wes","nek","ono","ana","iso","karo","aku","kowe","dewe",
      "dhewe","ngono","ki","piye","kepiye","mari","lah","ta","kok","arep","mau","sak","duwe","gak","nggak",
      "sesuk","wingi","saiki","mrene","mrono","endi","pira","piro","sopo","sapa","keno","kudu","ae","wae",
      "kon","tak","mbak","mas","pak","bu","yo","ngene","ngono","kepriye","piro","kabeh","wong","aku","kowe"}

def baca_tsv(p):
    rows = []
    with open(p, encoding='utf-8', errors='replace') as f:
        f.readline()
        for ln in f:
            c = ln.rstrip('\n').split('\t')
            if len(c) < 4: continue
            sesi, s, e, teks = c[0].strip(), c[1].strip(), c[2].strip(), c[3].strip()
            if not teks or not sesi: continue
            def dt(x):
                q = [int(v) for v in x.split(':')]
                return q[0]*3600 + q[1]*60 + q[2]
            try: a, b = dt(s), dt(e)
            except Exception: continue
            if b - a < 1.0 or b - a > 10: continue
            rows.append((sesi, a, b, teks))
    return rows

def kelas(teks):
    w = [x.lower().strip('.,!?";:') for x in re.findall(r"[\w'-]+", teks)]
    if not w: return 'id'
    f = sum(1 for x in w if x in JV) / len(w)
    return 'jv' if f >= 0.30 else ('id' if f <= 0.12 else 'campur')

def potong(mp3, a, b, keluar):
    subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-y','-ss',str(a),'-to',str(b),'-i',mp3,
                    '-ar','16000','-ac','1','-c:a','pcm_s16le',keluar], check=True)

def _potong(a, s, i, k):
    """potong segmen s ke berkas sementara; kembalikan jalur atau None bila gagal/terlalu pendek."""
    dst = f'/tmp/_coll/{i}_{k}.wav'
    try:
        potong(os.path.join(a.mp3dir, f'{s[0]}.mp3'), s[1], s[2], dst)
    except Exception:
        return None
    return dst if os.path.getsize(dst) >= 4000 else None

def gabung(potongan, keluar):
    with open('/tmp/_daftar.txt','w') as f:
        for p in potongan: f.write(f"file '{p}'\n")
    subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-y','-f','concat','-safe','0',
                    '-i','/tmp/_daftar.txt','-ar','16000','-ac','1','-c:a','pcm_s16le',keluar], check=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tsv', required=True); ap.add_argument('--mp3dir', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--n', type=int, default=12000)
    ap.add_argument('--seed', type=int, default=20260912)
    # MODE (12 Sep 2026). 'campur' = sambungan ANTAR-sesi (rancangan pertama: adjasensi baru, tapi
    # penutur/kanal melompat di tiap sambung). 'sesi' = seluruh potongan dari SATU sesi perekaman yang
    # sama dan berdekatan waktunya, jadi satu penutur & satu kanal — persis bentuk data dev (javind:
    # ujaran campur kode oleh SATU penutur). Ukuran pendukung: 100 sesi punya >=3 segmen jv DAN >=3 id
    # (5.258 segmen), jadi mode ini sanggup 9.000 klip. Vonis telinga 8 Sep atas rancangan penutur-
    # campur: "ancur, tumpang tindih, ngawur".
    ap.add_argument('--mode', choices=['campur', 'sesi'], default='campur')
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out,'wav'), exist_ok=True); os.makedirs('/tmp/_coll', exist_ok=True)
    seg = baca_tsv(a.tsv); print(f'segmen Jember: {len(seg)}', flush=True)
    K = {k: [s for s in seg if kelas(s[3]) == k] for k in ('jv','id','campur')}
    print('kelas:', {k: len(v) for k, v in K.items()}, flush=True)
    assert len(K['jv']) >= 300 and len(K['id']) >= 300, 'segmen per kelas kurang'
    mp3 = [f for f in os.listdir(a.mp3dir) if f.endswith('.mp3')]
    assert mp3, f'tidak ada mp3 di {a.mp3dir}'
    tersedia = set(f[:-4] for f in mp3)
    rnd = random.Random(a.seed); n_ok = 0
    # untuk mode 'sesi': sesi perekaman yang punya cukup segmen jv DAN id, sudah terurut waktu
    SESI = []
    if a.mode == 'sesi':
        per = {}
        for s in seg:
            if s[0] in tersedia: per.setdefault(s[0], []).append(s)
        for nm, lst in per.items():
            c = collections.Counter(kelas(x[3]) for x in lst)
            if c['jv'] >= 2 and c['id'] >= 2:
                SESI.append(sorted(lst, key=lambda x: x[1]))
        SESI.sort(key=lambda l: l[0][0])
        print(f'[sesi] sesi layak: {len(SESI)}', flush=True)
        assert len(SESI) >= 20, 'sesi layak kurang'
    # RESUME (skip-done): klip yang SUDAH ada dilewati. Nomor i ditentukan benih, jadi urutannya deterministik —
    # relaunch setelah eviksi MELANJUTKAN, bukan mengulang dari nol.
    sudah = set()
    if os.path.exists(os.path.join(a.out, 'manifest.jsonl')):
        sudah = {json.loads(l)['id'] for l in open(os.path.join(a.out,'manifest.jsonl'),encoding='utf-8') if l.strip()}
        print(f'RESUME: {len(sudah)} klip sudah ada, dilewati', flush=True)
        n_ok = len(sudah)
    for i in range(a.n):
        if f'coll_{i:06d}' in sudah: continue
        pot, teks = [], []
        if a.mode == 'sesi':
            lst = SESI[rnd.randrange(len(SESI))]
            # jendela 6 segmen berurutan waktu = penutur & kanal sama; pola kelas ditentukan i
            pola = [('jv','id'), ('id','jv'), ('jv','id','jv'), ('id','jv','id'), ('jv','campur','id')][i % 5]
            m = rnd.randrange(max(1, len(lst) - 6))
            jend = lst[m:m + 6] or lst[:6]
            for kk in pola:
                kand = [x for x in jend if kelas(x[3]) == kk and x not in pot]
                if not kand: kand = [x for x in lst if kelas(x[3]) == kk and x not in pot]
                if not kand: continue
                pot.append(rnd.choice(kand))
            if len(pot) < 2: continue
            pot.sort(key=lambda x: x[1])          # urutan waktu asli dipertahankan
            berkas = []
            for k, x in enumerate(pot):
                p = _potong(a, x, i, k)
                if p: berkas.append((p, x[3]))
            if len(berkas) < 2: continue
            pot = [p for p, _ in berkas]; teks = [t for _, t in berkas]
        else:
            pola = [('jv','id'), ('id','jv'), ('jv','campur','id'), ('jv','id','jv'), ('id','campur','jv')][i % 5]
            sesi = set()
            for kk in pola:
                for _coba in range(6):
                    s = rnd.choice(K[kk])
                    if s[0] not in tersedia: continue
                    if kk != 'id' and s[0] in sesi and len(pot) > 0: continue   # sebisanya beda sesi = adjacency baru
                    dst = f'/tmp/_coll/{i}_{len(pot)}.wav'
                    try: potong(os.path.join(a.mp3dir, f'{s[0]}.mp3'), s[1], s[2], dst)
                    except Exception: continue
                    if os.path.getsize(dst) < 4000: continue
                    pot.append(dst); teks.append(s[3]); sesi.add(s[0]); break
        if len(pot) < 2: continue
        keluar = os.path.join(a.out,'wav',f'coll_{i:06d}.wav')
        try: gabung(pot, keluar)
        except Exception: continue
        if os.path.getsize(keluar) < 10000: continue
        n_ok += 1
        with open(os.path.join(a.out,'manifest.jsonl'),'a',encoding='utf-8') as f:
            f.write(json.dumps({'id': f'coll_{i:06d}', 'sumber': 'collage',
                                'audio': os.path.join('wav', f'coll_{i:06d}.wav'),
                                'text_raw': ' '.join(t for t in teks if t), 'tag': 'campur'}, ensure_ascii=False)+'\n')
        if n_ok % 250 == 0: print(f'DENYUT collage {i}/{a.n} · jadi {n_ok}', flush=True)
    print(f'SELESAI collage jadi {n_ok} dari {a.n}', flush=True)
    assert n_ok >= a.n * 0.8, f'hanya {n_ok}/{a.n}'
    return 0

if __name__ == '__main__':
    sys.exit(main())
