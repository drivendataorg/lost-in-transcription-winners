#!/usr/bin/env python3
"""DEKODE ZS KELUARGA BARU-3 (1 Okt; user: "cari model beda keluarga, uji beberapa") — NATIVE transformers 5.x:
  cohere_es / cohere_en = Cohere Transcribe 03-2026 (2B AED, Apache-2.0; mirror evewashere/...-ungated, hash 5/5 berkas LFS = repo resmi CohereLabs) — language wajib (tanpa deteksi otomatis).
  voxrt = mistralai/Voxtral-Mini-4B-Realtime-2602 (Apache-2.0; encoder kausal dilatih dari nol + LM 3,4B; bahasa otomatis).
Klip > --ambang dtk dipotong ≤ --potong dtk dgn PEMOTONG PAKET (bangun_unit_fn = qwen_asr 0.0.6); tiap potongan didekode sendiri, digabung spasi (mentah).
Atensi: flash_attention_2 dicoba DULU; bila model menolak ⇒ sdpa + baris 'ATENSI sdpa (FA2 ditolak: …)' (aturan user: sdpa hanya dgn memberi tahu user — dilaporkan).
HANYA statistik ke stdout (tak mencetak teks); hyp ke jsonl {id, text, n_pot}. RESUME per id. DENYUT tiap 25 klip.
Pakai: dekode_zs3.py --model cohere_es|cohere_en|voxrt --daftar a.jsonl --keluar hyp.jsonl"""
import argparse, json, os, sys, tempfile, time
import numpy as np, soundfile as sf, torch
ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True, choices=('cohere_es', 'cohere_en', 'voxrt')); ap.add_argument('--daftar', required=True); ap.add_argument('--keluar', required=True)
ap.add_argument('--ambang', type=float, default=30.0); ap.add_argument('--potong', type=float, default=28.0); ap.add_argument('--kemas', default=os.path.dirname(os.path.abspath(__file__)))
ap.add_argument('--maks_token', type=int, default=440); ap.add_argument('--mp', default='', help='dir model (checkpoint FT) menggantikan repo bawaan'); a = ap.parse_args()
sys.path.insert(0, a.kemas)
from bangun_unit_fn import split_audio_into_chunks
import transformers
from transformers import AutoProcessor
t0 = time.time(); ATN = 'flash_attention_2'
def muat(kelas, mp):
    global ATN
    try: return kelas.from_pretrained(mp, torch_dtype=torch.bfloat16, attn_implementation='flash_attention_2', device_map='cuda:0').eval()
    except Exception as e:
        ATN = f'sdpa (FA2 ditolak: {type(e).__name__}: {str(e)[:120]})'; print(f'ATENSI {ATN}', flush=True)
        return kelas.from_pretrained(mp, torch_dtype=torch.bfloat16, attn_implementation='sdpa', device_map='cuda:0').eval()
if a.model.startswith('cohere'):
    from transformers import CohereAsrForConditionalGeneration
    MP = a.mp or 'evewashere/cohere-transcribe-03-2026-ungated'; LANG = a.model.split('_')[1]
    proc = AutoProcessor.from_pretrained(MP); m = muat(CohereAsrForConditionalGeneration, MP)
    def dekode(y):
        x = proc(y, sampling_rate=16000, return_tensors='pt', language=LANG); ci = x.pop('audio_chunk_index', None)
        x = {k: (v.to(m.device, dtype=m.dtype) if torch.is_floating_point(v) else v.to(m.device)) for k, v in x.items()}
        with torch.inference_mode(): g = m.generate(**x, max_new_tokens=a.maks_token)
        t = proc.decode(g, skip_special_tokens=True, audio_chunk_index=ci, language=LANG)
        return t[0] if isinstance(t, (list, tuple)) else t
else:
    from transformers import VoxtralRealtimeForConditionalGeneration
    MP = 'mistralai/Voxtral-Mini-4B-Realtime-2602'
    proc = AutoProcessor.from_pretrained(MP); m = muat(VoxtralRealtimeForConditionalGeneration, MP)
    def dekode(y):
        x = proc(y, return_tensors='pt').to(m.device, dtype=m.dtype)
        with torch.inference_mode(): g = m.generate(**x, max_new_tokens=a.maks_token)
        return proc.batch_decode(g, skip_special_tokens=True)[0]
print(f'model {MP} · kelas {type(m).__name__} · transformers {transformers.__version__} · torch {torch.__version__} · atensi {ATN.split(" (")[0]} · dimuat {time.time()-t0:.0f} dtk', flush=True)
rows = [json.loads(l) for l in open(a.daftar, encoding='utf-8') if l.strip()]
sudah = {json.loads(l)['id'] for l in open(a.keluar, encoding='utf-8') if l.strip()} if os.path.exists(a.keluar) else set()
t0 = time.time(); dur = 0.0; n = npot = kosong = 0; ntok = []
with open(a.keluar, 'a', encoding='utf-8') as fo:
    for r in rows:
        if r['id'] in sudah: continue
        y, sr = sf.read(r['audio'], dtype='float32'); y = y.mean(1) if y.ndim > 1 else y; assert sr == 16000, sr; dur += len(y) / sr
        pots = split_audio_into_chunks(y, sr, a.potong) if len(y) / sr > a.ambang else [y]
        teks = []
        for c in pots:
            t = (dekode(np.asarray(c, dtype=np.float32)) or '').strip(); teks.append(t); ntok.append(len(t.split()))
        npot += len(pots) if len(pots) > 1 else 0
        t = ' '.join(x for x in teks if x); kosong += not t
        fo.write(json.dumps({'id': r['id'], 'text': t, 'n_pot': len(pots)}, ensure_ascii=False) + '\n'); fo.flush(); n += 1
        if n % 25 == 0: print(f'  DENYUT {n}/{len(rows)-len(sudah)} · {time.time()-t0:.0f} dtk', flush=True)
print(f'SELESAI {os.path.basename(a.daftar)} {a.model}: {n} klip · audio {dur/60:.1f} mnt dlm {time.time()-t0:.0f} dtk · potongan (klip dipotong) {npot} · kosong {kosong}'
      f' · kata/potongan maks {max(ntok) if ntok else 0} · atensi {ATN.split(" (")[0]}', flush=True)
