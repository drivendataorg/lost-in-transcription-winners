#!/usr/bin/env python3
"""KONVERSI SUARA kNN-VC (24 Sep): suara TTS sintetis → warna suara PENUTUR ASLI Bangor Miami (rekaman rumah nyata, publik, sudah sah dipakai).
Asal: kalibrasi 0805k2 — gema/latar TIDAK menaikkan median WER Omni (2,6→3,5 vs devset 7,9) tanpa merusak label ⇒ kesenjangan = SUARA TTS itu sendiri.
Perintah user: "mungkin ada tool di github atau internet untuk merubah dataset sintesis menjadi seperti asli".
CARA: kNN-VC (github bshall/knn-vc, MIT): fitur WavLM tiap bingkai sumber diganti rata-rata k tetangga terdekatnya di kumpulan bingkai penutur rujukan,
lalu HiFiGAN (prematched) mensintesis. Isi & waktu bicara = sintetis (label tetap), warna suara/napas/mikrofon = manusia asli.
Kolam rujukan: per (sesi, penutur) Bangor NON-VAL, hanya ujaran ≥1,5 dtk yang TIDAK tumpang-tindih penutur lain (bersih), ≥ --min_dtk, dipotong s/d --pool_dtk.
Persona sintetis → kolam deterministik (crc32 persona) ⇒ satu persona = satu suara asli di seluruh percakapan.
RESUME: potongan rujukan, matching set (.pt) & wav keluaran skip-done. DENYUT tiap 100 klip. Hanya statistik dicetak (tanpa teks).
Pakai: vc_konversi.py --ujaran U --audio DIR_BANGOR --manifest SYN.jsonl --out DIR [--batas N] [--topk 4]"""
import argparse, collections, csv, json, os, subprocess, time, zlib
import soundfile as sf
import torch

VAL = {'herring1', 'maria1', 'maria2', 'maria16', 'maria18', 'maria19', 'sastre1', 'zeledon1'}
ap = argparse.ArgumentParser()
for k in ('ujaran', 'audio', 'manifest', 'out'): ap.add_argument(f'--{k}', required=True)
ap.add_argument('--min_dtk', type=float, default=180); ap.add_argument('--pool_dtk', type=float, default=480)
ap.add_argument('--topk', type=int, default=4); ap.add_argument('--batas', type=int, default=0)
# 24 Sep (keputusan user): suara ANAK tidak dipakai sbg suara tujuan dataset sintetis ⇒ --umur_min 18 membuang kolam ber-umur TERCATAT < 18;
#   umur tak tercatat TETAP dipakai. Data Bangor sendiri tidak diubah. Bawaan 0 = perilaku lama persis (63 kolam).
ap.add_argument('--umur_min', type=int, default=0)
a = ap.parse_args()
t_mulai = time.time()

# 1. kolam rujukan: ujaran bersih (tanpa tumpang-tindih penutur lain) per (sesi, penutur)
U = collections.defaultdict(list)
for s, spk, t0, t1, txt in csv.reader(open(a.ujaran, encoding='utf-8'), delimiter='\t'):
    if s not in VAL and txt.strip(): U[s].append((int(t0) / 1000, int(t1) / 1000, spk))
aud = {}
for root, _, fs in os.walk(a.audio):
    for f in fs:
        st, ext = os.path.splitext(f)
        if ext.lower() in ('.mp3', '.wav', '.flac', '.m4a') and st in U: aud[st] = os.path.join(root, f)
assert len(aud) >= 40, f'audio sesi Bangor kurang: {len(aud)}'
UMUR = {}
for root, _, fs in os.walk(a.audio):
    for f in fs:
        if not f.endswith('.cha'): continue
        for l in open(os.path.join(root, f), encoding='utf-8', errors='replace'):
            if l.startswith('@ID:'):
                p = l.split('|')
                if len(p) > 3 and p[3].split(';')[0].strip().isdigit(): UMUR[f'{f[:-4]}_{p[2].strip()}'] = int(p[3].split(';')[0])
kolam = {}; keluar_anak = []
for s in sorted(aud):
    u = sorted(U[s]); per = collections.defaultdict(list)
    for i, (t0, t1, spk) in enumerate(u):
        if t1 - t0 < 1.5: continue
        tabrak = any(o[2] != spk and o[0] < t1 and o[1] > t0 for o in u[max(0, i - 8):i + 8] if o is not u[i])
        if not tabrak: per[spk].append((t0, t1))
    for spk, seg in per.items():
        tot = sum(t1 - t0 for t0, t1 in seg)
        if tot < a.min_dtk: continue
        if a.umur_min and f'{s}_{spk}' in UMUR and UMUR[f'{s}_{spk}'] < a.umur_min: keluar_anak.append(UMUR[f'{s}_{spk}']); continue
        langkah = max(1, int(tot // a.pool_dtk) + 1); pilih = seg[::langkah]           # sebar merata sepanjang sesi
        kolam[f'{s}_{spk}'] = (aud[s], pilih)
nama_kolam = sorted(kolam)
print(f'kolam rujukan {len(nama_kolam)} (sesi,penutur) dari {len(aud)} sesi non-VAL · '
      f'rata {sum(sum(t1 - t0 for t0, t1 in kolam[k][1]) for k in nama_kolam) / max(len(nama_kolam), 1):.0f} dtk/kolam · '
      f'anak dikeluarkan {len(keluar_anak)} (umur {sorted(keluar_anak)}) · umur tak tercatat dipakai {sum(1 for k in nama_kolam if k not in UMUR)}', flush=True)
assert len(nama_kolam) >= 20, 'kolam rujukan kurang dari 20'

# 2. model kNN-VC (torch.hub; bobot WavLM-Large + HiFiGAN prematched dari rilis github bshall/knn-vc)
knn = torch.hub.load('bshall/knn-vc', 'knn_vc', prematched=True, trust_repo=True, pretrained=True, device='cuda')

# 3. pemetaan persona → kolam, urut per kolam supaya matching set dimuat sekali
M = [json.loads(l) for l in open(a.manifest, encoding='utf-8') if l.strip()]
if a.batas: M = M[:a.batas]
for r in M: r['vc_ref'] = nama_kolam[zlib.crc32(r.get('persona', r['audio']).encode()) % len(nama_kolam)]
os.makedirs(f'{a.out}/wav', exist_ok=True); os.makedirs(f'{a.out}/ref', exist_ok=True)
grup = collections.defaultdict(list)
for r in M: grup[r['vc_ref']].append(r)
print(f'klip {len(M)} · persona {len({r.get("persona") for r in M})} · kolam terpakai {len(grup)}', flush=True)


def matching_set(k):
    pt = f'{a.out}/ref/{k}.pt'
    if os.path.exists(pt): return torch.load(pt)
    src, seg = kolam[k]; d = f'{a.out}/ref/{k}'; os.makedirs(d, exist_ok=True); paths = []
    for j, (t0, t1) in enumerate(seg):
        w = f'{d}/{j:04d}.wav'
        if not os.path.exists(w):
            subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-ss', f'{t0:.3f}', '-to', f'{t1:.3f}', '-i', src,
                            '-ac', '1', '-ar', '16000', w], check=True)
        if sf.info(w).frames >= 8000: paths.append(w)                    # ≥0,5 dtk nyata (potongan melewati akhir berkas = kosong)
    assert len(paths) >= 10, f'kolam {k}: potongan sah kurang ({len(paths)})'
    # 24 Sep (smoke 0835vc): VAD bawaan (trigger 7) memangkas potongan bising sampai 0 sampel ⇒ RuntimeError; batas ujaran sudah dari CHAT ⇒ VAD dimatikan
    ms = knn.get_matching_set(paths, vad_trigger_level=0).cpu(); torch.save(ms, pt + '.tmp'); os.replace(pt + '.tmp', pt)
    return ms


n = buat = 0; frames = []
with torch.inference_mode():
    for k in sorted(grup):
        ms = None
        for r in grup[k]:
            dst = f'{a.out}/wav/{os.path.basename(r["audio"])}'; n += 1
            if not (os.path.exists(dst) and os.path.getsize(dst) > 0):
                if ms is None: ms = matching_set(k).cuda(); frames.append(ms.shape[0])
                q = knn.get_features(r['audio'])
                y = knn.match(q, ms, topk=a.topk).cpu().numpy()
                sf.write(dst + '.tmp.wav', y, 16000); os.replace(dst + '.tmp.wav', dst); buat += 1
            r['audio_asal'] = r['audio']; r['audio'] = dst; r['tag'] = r.get('tag', 'syn_llm') + '_vc'
            r['duration'] = round(sf.info(dst).frames / 16000, 2)
            if n % 100 == 0: print(f'DENYUT {n}/{len(M)} · {(time.time() - t_mulai) / max(buat, 1):.2f} dtk/klip', flush=True)
with open(f'{a.out}/train_synaudio.jsonl', 'w', encoding='utf-8') as f:
    for r in M: f.write(json.dumps(r, ensure_ascii=False) + '\n')
if frames: print(f'bingkai rujukan per kolam: min {min(frames)} · median {sorted(frames)[len(frames) // 2]}', flush=True)
print(f'SELESAI n={n} · buat {buat} · lewat {n - buat} · {(time.time() - t_mulai) / 60:.1f} mnt', flush=True)
