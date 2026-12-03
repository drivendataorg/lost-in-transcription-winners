#!/usr/bin/env python3
"""123_qwen_tag.py — dekode Qwen3-ASR per unit dgn TAG BAHASA pilihan, JALUR RUNTIME PERSIS (26 Sep 2026; pra-registrasi RENCANA-V2 "UJI TAG BAHASA QWEN").
Salinan logika tahap_qwen() main_kolam3b.py (qwen-asr 0.0.6 + transformers 4.57.6, bf16, greedy, MAXNEW 448, batch 16) dan pemuatan audio runtime
(librosa.load mp3 → 16 kHz mono float32 → lib_segmen.segmen maks 28 dtk). Satu-satunya beda: awalan prompt.
  tag Indonesian = runtime ("language Indonesian<asr_text>") · Javanese = "language Javanese<asr_text>" · auto = tanpa awalan (model memilih bahasa;
  awalan "language X<asr_text>" dibuang dari keluaran).
Keluaran JSONL: {"id": <nama klip tanpa .mp3>, "u": [teks per unit], "tag": tag} — format sama dgn wasit/unit_*.jsonl.
Pakai: 123_qwen_tag.py --clips DIR --ids FILE --model DIR --tag Indonesian|Javanese|auto --out JSONL [--limit N]"""
import argparse, collections, json, os, re, sys, time
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('--clips', required=True); ap.add_argument('--ids', required=True); ap.add_argument('--model', required=True)
ap.add_argument('--tag', required=True, choices=['Indonesian', 'Javanese', 'auto']); ap.add_argument('--out', required=True)
ap.add_argument('--limit', type=int, default=0); ap.add_argument('--lib', default=os.path.join(os.path.dirname(os.path.abspath(__file__))))
# 28 Sep 2026 (jalur paket v23-A2-ulang main_kolam3w: FA2 + batch 32 + unit diurutkan panjang): opsi utk dump SETIA jalur baru; bawaan = jalur lama PERSIS (batch 16, tak diurutkan, attn bawaan).
ap.add_argument('--qb', type=int, default=16); ap.add_argument('--sort', action='store_true', help='urutkan unit dari terpanjang (= tahap_qwen 28 Sep)')
ap.add_argument('--attn', default='', choices=['', 'sdpa', 'flash_attention_2'], help="attn_implementation; '' = bawaan (jalur lama)")
a = ap.parse_args()
MAXNEW, QB, SEGMEN = 448, a.qb, 28.0   # = main_kolam3b.py bawaan (LIT_MAXNEW, LIT_QBATCH greedy, LIT_SEGMEN); QB dari --qb
sys.path.insert(0, a.lib); from lib_segmen import segmen as potong
import librosa, torch
from qwen_asr import Qwen3ASRModel
ids = [l.strip() for l in open(a.ids) if l.strip()][: a.limit or None]
U = []   # (klip, unit, audio)
for i in ids:
    y, _ = librosa.load(os.path.join(a.clips, i + '.mp3'), sr=16000, mono=True); y = y.astype(np.float32)
    for ui, s in enumerate(potong(y, 16000, maks=SEGMEN)): U.append((i, ui, s))
print(f'klip {len(ids)} · unit {len(U)}', flush=True)
if a.sort: U = sorted(U, key=lambda u: len(u[2]), reverse=True); print('unit diurutkan dari terpanjang', flush=True)
kw = {'attn_implementation': a.attn} if a.attn else {}
try:
    w = Qwen3ASRModel.from_pretrained(a.model, dtype=torch.bfloat16, device_map='cuda' if torch.cuda.is_available() else 'cpu', **kw)
except Exception as e:   # = penjaga muat_qwen paket: FA2 ditolak → sdpa, DICETAK
    if not kw: raise
    print(f'muat dgn {a.attn} GAGAL: {type(e).__name__}: {str(e)[:160]} → ulang dgn sdpa', flush=True); kw = {'attn_implementation': 'sdpa'}
    w = Qwen3ASRModel.from_pretrained(a.model, dtype=torch.bfloat16, device_map='cuda' if torch.cuda.is_available() else 'cpu', **kw)
model, proc = w.model, w.processor; model.eval()
print(f"attn={getattr(getattr(model, 'config', None), '_attn_implementation', '?')} (diminta {a.attn or 'bawaan'}) · batch {QB}", flush=True)
msgs = [{"role": "system", "content": ""}, {"role": "user", "content": [{"type": "audio", "audio": ""}]}]
base = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
prompt = base + ('' if a.tag == 'auto' else f'language {a.tag}<asr_text>')
SPES = sorted(set(proc.tokenizer.all_special_tokens), key=len, reverse=True)
LANG = collections.Counter()
def dekode(seqs, plen):
    if a.tag != 'auto':   # PERSIS runtime
        return [x.replace("\n", " ").strip() for x in proc.batch_decode(seqs[:, plen:], skip_special_tokens=True, clean_up_tokenization_spaces=False)]
    out = []
    for x in proc.batch_decode(seqs[:, plen:], skip_special_tokens=False, clean_up_tokenization_spaces=False):
        if '<asr_text>' in x:
            kepala, x = x.split('<asr_text>', 1); LANG[kepala.replace('language', '').strip() or '?'] += 1
        else:
            m = re.match(r'\s*language\s+(\S+)\s*', x); LANG[(m.group(1) if m else 'TANPA-AWALAN')] += 1; x = x[m.end():] if m else x
        for s in SPES: x = x.replace(s, '')
        out.append(x.replace("\n", " ").strip())
    return out
H = collections.defaultdict(list); t = time.time()
for i0 in range(0, len(U), QB):
    blok = U[i0:i0 + QB]; wavs = [y for _, _, y in blok]
    inputs = proc(text=[prompt] * len(wavs), audio=wavs, return_tensors="pt", padding=True).to(model.device).to(model.dtype); plen = inputs["input_ids"].shape[1]
    with torch.no_grad(): g = model.generate(**inputs, max_new_tokens=MAXNEW, do_sample=False)
    txt = dekode(g.sequences if hasattr(g, "sequences") else g, plen); assert len(txt) == len(wavs)
    for (ci, ui, _), s in zip(blok, txt): H[ci].append((ui, s))
    if (i0 // QB) % 10 == 0: print(f'DENYUT {min(i0 + QB, len(U))}/{len(U)} unit ({time.time() - t:.0f}s)', flush=True)
with open(a.out, 'w', encoding='utf-8') as f:
    for i in ids: f.write(json.dumps({'id': i, 'u': [s for _, s in sorted(H[i])], 'tag': a.tag}, ensure_ascii=False) + '\n')
print(f'SELESAI tag={a.tag} unit={len(U)} detik={time.time() - t:.0f}' + (f' bahasa-auto={dict(LANG)}' if a.tag == 'auto' else ''), flush=True)
