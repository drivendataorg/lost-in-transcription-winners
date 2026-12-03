#!/usr/bin/env python3
"""gemma4_zeroshot.py — ukur google/gemma-4-12B-it (Unified, encoder-free) ZERO-SHOT di dev 372: calon anggota ROVER dari keluarga LAIN.

Latar (23 Sep 2026, izin user "ok gasss"): temuan diagnostik 22 Sep = 56% posisi galat paket TIDAK punya satu pun kandidat benar di kolam.
Semua tuas yang sudah diuji hanya mengatur ulang suara antar kandidat yang SUDAH ada → semuanya mendarat di dalam derau. Kolam lintas-inti
≈0 karena 3 inti Omni berkorelasi (base sama, data sama). Gemma 4 12B Unified = arsitektur lain (encoder-free: gelombang mentah
diproyeksikan langsung ke embedding LLM), data lain, tokenizer lain → satu-satunya sumber yang bisa memasukkan KATA BENAR BARU ke kolam.
Skrip ini menghasilkan hyp.jsonl; VONIS sebenarnya dihitung oleh v2/analisis/103_minoritas.py (dekorelasi), BUKAN oleh WER di sini.
WER di sini hanya konteks — MERaLiON (17 Sep) dimatikan oleh WER tunggal tanpa pernah diukur dekorelasinya; kesalahan itu tidak diulang.

DOKCEK kartu HF google/gemma-4-12B-it (dibaca 23 Sep, bukan ingatan):
  (a) API resmi = AutoProcessor + AutoModelForMultimodalLM, apply_chat_template(messages, tokenize=True, return_dict=True,
      return_tensors='pt', add_generation_prompt=True) dgn blok {"type":"audio","audio": <path/url>};
  (b) "Audio supports a maximum length of 30 seconds" → segmentasi v13 ≤28 dtk (lib_segmen SAMA dgn v13) tetap sah;
  (c) prompt ASR resmi ada DUA bentuk di kartu — bagian snippet ("in its original language") dan bagian 6 ("in {LANGUAGE} into
      {LANGUAGE} text"). Keduanya dijalankan penuh (--prompt asli|jawa): model ZS peka prompt, dan dua prompt = dua calon sumber;
  (d) config model_type=gemma4_unified, transformers_version 5.10.0.dev0 → venv memakai transformers stabil ≥5.10;
  (e) lisensi apache-2.0, gated=False (api/models) → boleh masuk zip bila lolos gerbang.

Pakai: gemma4_zeroshot.py --model google/gemma-4-12B-it --dev dev_all.jsonl --wav $LIT_DATA/wav/dev --out DIR --prompt asli [--limit N]
"""
import argparse, json, os, re, sys, tempfile, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True); ap.add_argument('--dev', required=True); ap.add_argument('--wav', required=True)
ap.add_argument('--out', required=True); ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--prompt', choices=['asli', 'jawa', 'kita'], default='asli')
ap.add_argument('--maks_baru', type=int, default=256)
ap.add_argument('--attn', default='flash_attention_2')   # IZIN-SDPA-USER 2026-09-23 (aturan user: "sdpa boleh dipakai jika fa2 tdk bisa dan tidak lebih cepat")
a = ap.parse_args()
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True); T0 = time.time()
def log(*x): print(f'[{time.time()-T0:7.1f}s]', *x, flush=True)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'latih'))
from lib_segmen import segmen as potong
src = open(HERE / 'main_v13.py', encoding='utf-8').read().split('\n')
ns = {'re': re, 'os': os}; exec("RUN = 6\nCAP = 4.0\nP_Q = 0.31\n", ns); exec('\n'.join(src[131:240]), ns)
kata, lev, normalize_text = ns['kata'], ns['lev'], ns['normalize_text']

import torch, soundfile as sf, transformers
# GERBANG K7 (aturan user 19 Sep): flash-attn 2 WAJIB terpasang & terimpor. Wheel tetap dipasang walau attn=sdpa,
# supaya "tak terpasang" tak bisa menyamar jadi "tak didukung".
# 23 Sep 1845g4 TERUKUR di RTX PRO 6000 Blackwell: FA2 forward MENOLAK Gemma 4 —
#   `RuntimeError: FlashAttention forward only supports head dimension at most 256`.
# Ini batas kernel, bukan salah pasang. Aturan user ("sdpa boleh dipakai jika fa2 tdk bisa dan tidak lebih cepat") berlaku,
# dan pilihannya EKSPLISIT lewat --attn (tanpa fallback senyap: nilai yang dipakai dicetak & masuk hasil.json).
import flash_attn  # noqa: F401  — gagal di sini = venv salah, jangan lanjut
log(f'flash_attn {flash_attn.__version__} · transformers {transformers.__version__} · torch {torch.__version__} · GPU {torch.cuda.get_device_name(0)}')
assert tuple(int(x) for x in transformers.__version__.split('.')[:2]) >= (5, 10), f'butuh transformers >=5.10, ada {transformers.__version__}'

from transformers import AutoProcessor, AutoModelForMultimodalLM
proc = AutoProcessor.from_pretrained(a.model)
t = time.time()
model = AutoModelForMultimodalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation=a.attn).to('cuda').eval()   # IZIN-SDPA-USER 2026-09-23
log(f'model dimuat {a.model} ({time.time()-t:.0f}s) · VRAM {torch.cuda.memory_allocated()/2**30:.1f} GiB')
gaya = getattr(getattr(model, 'config', None), '_attn_implementation', '?')
assert gaya == a.attn, f'GERBANG K7: attn aktif = {gaya}, diminta {a.attn}'
print(f'GERBANG-K7 OK: attn aktif = {gaya} (diminta {a.attn})', flush=True)

EKOR = ("\n\nFollow these specific instructions for formatting the answer:\n"
        "* Only output the transcription, with no newlines.\n"
        "* When transcribing numbers, write the digits, i.e. write 1.7 and not one point seven, and write 3 instead of three.")
# KOREKSI USER 23 Sep 20:47 (penutur Jawa): "Javanese text" itu AMBIGU — bisa terbaca sebagai **aksara Jawa (Hanacaraka)**,
# bukan bahasa Jawa beraksara Latin. Rujukan dev/tes kita seluruhnya LATIN (ejaan fonetik informal Jateng). Prompt 'jawa'
# yang kuambil mentah dari kartu Gemma karena itu cacat rancangan — aku memutuskan soal linguistik tanpa bertanya ke penutur Jawa
# di ruangan ini (memori `user-penutur-jawa`). Prompt 'kita' = instruksi ASR yang SUDAH TERBUKTI di stack kita
# (`70_sft_omni.py` INSTR + `main_v13.py`), ditambah penegasan aksara Latin secara eksplisit.
TEKS = {'asli': "Transcribe the following speech segment in its original language." + EKOR,
        'jawa': "Transcribe the following speech segment in Javanese into Javanese text." + EKOR,
        'kita': ("Transcribe this speech exactly as spoken, using the Latin alphabet. The speakers mix Indonesian and "
                 "Javanese; keep every word in the language it was spoken and do not translate." + EKOR)}[a.prompt]
log(f'prompt={a.prompt} :: {TEKS.splitlines()[0]}')

dev = [json.loads(l) for l in open(a.dev, encoding='utf-8')]
if a.limit: dev = dev[:a.limit]
TMP = tempfile.mkdtemp(prefix='g4seg_')
# RESUME per-klip (gerbang praterbang: kerugian preempt <=5 mnt di SEMUA fase). hyp.jsonl ditambah, bukan ditimpa;
# klip yang sudah ada id-nya dilewati. WER dihitung ULANG dari berkas di akhir, jadi angka tidak bergantung pada urutan restart.
SUDAH = set()
if (OUT / 'hyp.jsonl').exists():
    for l in open(OUT / 'hyp.jsonl', encoding='utf-8'):
        try: SUDAH.add(json.loads(l)['id'])
        except Exception: pass
    log(f'RESUME: {len(SUDAH)} klip sudah ada di hyp.jsonl, dilewati')
hyp = open(OUT / 'hyp.jsonl', 'a', encoding='utf-8'); n_seg = 0; t_gen = 0.0; kosong = 0
for k, d in enumerate(dev):
    if d['id'] in SUDAH: continue
    y, sr = sf.read(os.path.join(a.wav, d['id'] + '.wav'), dtype='float32'); assert sr == 16000
    if y.ndim > 1: y = y.mean(axis=1)
    teks = []
    for u, s in enumerate(potong(y, sr, maks=28.0)):
        wp = os.path.join(TMP, f'{d["id"]}_{u}.wav'); sf.write(wp, s, sr)
        msgs = [{'role': 'user', 'content': [{'type': 'text', 'text': TEKS}, {'type': 'audio', 'audio': wp}]}]
        inputs = proc.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors='pt',
                                          add_generation_prompt=True).to(model.device)
        ilen = inputs['input_ids'].shape[-1]
        tg = time.time()
        with torch.no_grad(): o = model.generate(**inputs, max_new_tokens=a.maks_baru, do_sample=False)
        t_gen += time.time() - tg; n_seg += 1
        teks.append(proc.decode(o[0][ilen:], skip_special_tokens=True).replace('\n', ' ').strip())
        os.remove(wp)
    h = ' '.join(x for x in teks if x); kosong += not h
    hyp.write(json.dumps({'id': d['id'], 'text': h}, ensure_ascii=False) + '\n'); hyp.flush(); os.fsync(hyp.fileno())
    if (k + 1) % 25 == 0 or k + 1 == len(dev):
        log(f'DENYUT {k+1}/{len(dev)} klip · {t_gen/max(n_seg,1):.2f} dtk/potongan')
hyp.close()
# WER dihitung ULANG dari hyp.jsonl (bukan dari akumulator) supaya restart tidak menggeser angka.
HP = {}
for l in open(OUT / 'hyp.jsonl', encoding='utf-8'):
    d = json.loads(l); HP[d['id']] = d['text']
E = N = 0; kosong = 0
for d in dev:
    h = HP.get(d['id'], ''); kosong += not h
    R = normalize_text(d['ref']).split(); E += lev(kata(h), R); N += len(R)
w = E / max(N, 1)
hasil = {'model': a.model, 'prompt': a.prompt, 'n': len(dev), 'n_hyp': len(HP), 'wer_v13norm': round(w, 4), 'kosong': kosong, 'potongan': n_seg,
         'dtk_per_potongan': round(t_gen / max(n_seg, 1), 3), 'vram_puncak_gib': round(torch.cuda.max_memory_allocated() / 2**30, 1),
         'transformers': transformers.__version__, 'attn': gaya,
         'catatan': 'WER = konteks saja; VONIS dari 103_minoritas.py (dekorelasi kata benar UNIK)'}
json.dump(hasil, open(OUT / 'hasil.json', 'w'), indent=1)
print('HASIL', json.dumps(hasil), flush=True)
