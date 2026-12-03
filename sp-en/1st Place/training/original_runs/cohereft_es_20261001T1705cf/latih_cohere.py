#!/usr/bin/env python3
"""LATIH COHERE-FT (1 Okt) — Cohere Transcribe 03-2026 (2B AED, Apache-2.0) FINE-TUNE PENUH di Bangor non-VAL + DS-3 sintetis (data = resep Whisper-FT v12,
bangun_whisper.py), utk calon KELUARGA KE-6 di atas v14t (ZS 1450z3: dev +pasca es 27,53 (A 34,94 · B 16,26) — zona FT menurut pra-daftar 14:50).
HIPOTESIS (SEBELUM latih): Cohere-FT sendiri dev ≤ 13 (pola Whisper: ZS ±29 → FT ±10–11) ⇒ vonis kolam K6 (harness/ganti_whisperft.py). > 15 ⇒ tutup.
Resep: prompt = prompt NATIVE processor (language='es', tanda baca bawaan) — DIAMBIL dari processor, bukan ditulis tangan; target = token teks rujukan + EOS;
  loss hanya pada target (prompt −100). Bobot fp32 + autocast bf16 (AdamW stabil), lr 1e-5 cosine, warmup 30, batch efektif 32, clip 1.0.
  Augmentasi = Whisper-FT (derau SNR 10–30 dB p0,4 · gain ±6 dB p0,5 · tempo 0,9–1,1 p0,3).
Atensi: flash_attention_2 dicoba dulu; model menolak (probe 1450z3) ⇒ sdpa + dilaporkan (aturan user). Simpan tiap --simpan (model lengkap + optim utk RESUME).
Gerbang dini: loss langkah pertama < 4 (label/kolator salah ⇒ GAGAL keras). HANYA angka ke stdout.
Pakai: latih_cohere.py --model DIR --data a.jsonl[,b.jsonl] --out DIR [--langkah 600] [--simpan 200] [--smoke]"""
import argparse, glob, inspect, json, math, os, random, shutil, sys, time
import numpy as np, soundfile as sf, torch
from transformers import AutoProcessor, CohereAsrForConditionalGeneration
ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True); ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--langkah', type=int, default=600); ap.add_argument('--simpan', type=int, default=200); ap.add_argument('--lr', type=float, default=1e-5)
ap.add_argument('--bs', type=int, default=16); ap.add_argument('--ga', type=int, default=2); ap.add_argument('--warmup', type=int, default=30)
ap.add_argument('--lang', default='es'); ap.add_argument('--seed', type=int, default=20261001); ap.add_argument('--smoke', action='store_true')
a = ap.parse_args()
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
t0 = time.time(); log = lambda *x: print(f'[{time.time()-t0:7.0f}s]', *x, flush=True)
rows = [r for p in a.data.split(',') for r in map(json.loads, open(p, encoding='utf-8')) if r.get('duration', 0) <= 29.9 and r.get('ref', '').strip()]
assert len(rows) >= (2 if a.smoke else 1000), f'data latih kurang: {len(rows)}'
log(f'data latih {len(rows)} baris · jam {sum(r["duration"] for r in rows)/3600:.1f}')
proc = AutoProcessor.from_pretrained(a.model); tok = proc.tokenizer
ATN = 'flash_attention_2'
try: model = CohereAsrForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.float32, attn_implementation='flash_attention_2').cuda()
except Exception as e:
    ATN = f'sdpa (FA2 ditolak: {type(e).__name__})'; log(f'ATENSI {ATN}')
    model = CohereAsrForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.float32, attn_implementation='sdpa').cuda()
sig = list(inspect.signature(model.forward).parameters); log(f'forward args {sig[:12]}')
x0 = proc(np.zeros(16000, np.float32), sampling_rate=16000, return_tensors='pt', language=a.lang)
log(f'kunci processor {sorted(x0.keys())}')
PK = 'decoder_input_ids' if 'decoder_input_ids' in x0 else 'input_ids'; assert PK in x0, 'processor tak mengembalikan prompt dekoder'
PROMPT = x0[PK][0].tolist(); EOS = tok.eos_token_id
assert isinstance(EOS, int) and EOS not in PROMPT[:1] and len(PROMPT) >= 2, ('prompt/eos', len(PROMPT), EOS)
log(f'prompt {len(PROMPT)} token · eos {EOS} · atensi {ATN.split(" (")[0]}')
FK = [k for k in x0.keys() if k not in (PK, 'audio_chunk_index') and k != 'decoder_attention_mask']; log(f'kunci fitur {FK}')
teks_id = lambda s: tok(' '.join(s.split()), add_special_tokens=False).input_ids
def audio(r):
    y, sr = sf.read(r['audio'], dtype='float32'); y = y.mean(1) if y.ndim > 1 else y; assert sr == 16000, (r['audio'], sr)
    tt = random.uniform(0.9, 1.1)
    if random.random() < 0.3 and len(y) / tt <= 29.9 * 16000:
        n = int(len(y) / tt); y = np.interp(np.linspace(0, len(y) - 1, n), np.arange(len(y)), y).astype(np.float32)
    if random.random() < 0.5: y = y * 10 ** (random.uniform(-6, 6) / 20)
    if random.random() < 0.4:
        p = float(np.mean(y ** 2)) + 1e-10; y = y + np.random.randn(len(y)).astype(np.float32) * math.sqrt(p / 10 ** (random.uniform(10, 30) / 10))
    return y[:int(29.9 * 16000)]
def batch(rs):
    ys = [audio(r) for r in rs]; lab = [PROMPT + teks_id(r['ref']) + [EOS] for r in rs]
    x = proc(ys, sampling_rate=16000, return_tensors='pt', language=a.lang)
    feat = {k: (x[k].to('cuda', torch.float32) if torch.is_floating_point(x[k]) else x[k].to('cuda')) for k in FK}
    L = max(len(s) for s in lab); assert L <= 448, f'target {L} token > 448'
    pad = tok.pad_token_id if tok.pad_token_id is not None else EOS
    dec = torch.full((len(lab), L - 1), pad, dtype=torch.long); lb = torch.full((len(lab), L - 1), -100, dtype=torch.long)
    for k, s in enumerate(lab):
        dec[k, :len(s) - 1] = torch.tensor(s[:-1]); lb[k, :len(s) - 1] = torch.tensor(s[1:]); lb[k, :len(PROMPT) - 1] = -100
    dm = (torch.arange(L - 1)[None, :] < torch.tensor([len(s) - 1 for s in lab])[:, None]).long()
    return feat, dec.cuda(), lb.cuda(), dm.cuda()
os.makedirs(a.out, exist_ok=True)
ck = sorted((d for d in glob.glob(os.path.join(a.out, 'langkah_*')) if os.path.exists(os.path.join(d, 'optim.pt'))), key=lambda d: int(d.rsplit('_', 1)[1]))
mulai = 0
if ck:
    model = CohereAsrForConditionalGeneration.from_pretrained(ck[-1], torch_dtype=torch.float32, attn_implementation=ATN.split(' ')[0]).cuda(); mulai = int(ck[-1].rsplit('_', 1)[1]); log(f'RESUME dari {ck[-1]}')
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / a.warmup if s < a.warmup else 0.5 * (1 + math.cos(math.pi * (s - a.warmup) / max(1, a.langkah - a.warmup))))
if ck:
    st = torch.load(os.path.join(ck[-1], 'optim.pt'), map_location='cuda', weights_only=False); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched'])
    random.setstate(st['py']); np.random.set_state(st['np'])
log(f'param latih {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.0f} M')
model.train(); urut = []; nan = 0; rl = []; diag = False
for step in range(mulai, a.langkah):
    opt.zero_grad(set_to_none=True); tot = 0.0
    for _ in range(a.ga):
        if len(urut) < a.bs: urut += random.sample(range(len(rows)), len(rows))
        feat, dec, lb, dm = batch([rows[urut.pop()] for _ in range(a.bs)])
        kw = dict(feat, decoder_input_ids=dec)
        if 'decoder_attention_mask' in sig: kw['decoder_attention_mask'] = dm
        # 1 Okt (1630cf smoke: loss bawaan 11,75): loss DIHITUNG SENDIRI dari logits (posisi t memprediksi dec[t+1] = lb[t]) — tak bergantung konvensi geser internal model
        with torch.autocast('cuda', dtype=torch.bfloat16): out = model(**kw)
        lg = out.logits.float(); loss_ce = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), lb.reshape(-1), ignore_index=-100)
        if step == mulai and not diag:
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16): lm = model(**kw, labels=lb).loss
            sh = torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), lb[:, 1:].reshape(-1), ignore_index=-100)
            log(f'DIAG loss sendiri {float(loss_ce):.3f} · loss bawaan(labels) {float(lm):.3f} · loss bila geser-ganda {float(sh):.3f} · logits {tuple(lg.shape)} · dec {tuple(dec.shape)}'); diag = True
        loss = loss_ce / a.ga
        if not torch.isfinite(loss): nan += 1; continue
        loss.backward(); tot += float(loss)
    if nan > max(3, 0.02 * (step + 1) * a.ga): raise SystemExit(f'NaN terlalu sering: {nan}')
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); rl.append(tot)
    if step == mulai: log(f'loss langkah pertama {tot:.3f}'); assert tot < 4, f'loss awal {tot:.2f} terlalu tinggi (label/kolator salah?)'
    if (step + 1) % 10 == 0: log(f'DENYUT langkah {step+1}/{a.langkah} loss {np.mean(rl[-10:]):.3f} lr {sched.get_last_lr()[0]:.2e} nan {nan}')
    if (step + 1) % a.simpan == 0 or step + 1 == a.langkah:
        d = os.path.join(a.out, f'langkah_{step+1}'); model.save_pretrained(d, safe_serialization=True); proc.save_pretrained(d)
        torch.save({'opt': opt.state_dict(), 'sched': sched.state_dict(), 'py': random.getstate(), 'np': np.random.get_state()}, os.path.join(d, 'optim.pt'))
        ada = sorted((x for x in glob.glob(os.path.join(a.out, 'langkah_*')) if os.path.exists(os.path.join(x, 'optim.pt'))), key=lambda x: int(x.rsplit('_', 1)[1]))
        for x in ada[:-2]: os.remove(os.path.join(x, 'optim.pt'))   # aturan user: 2 checkpoint terakhir LENGKAP; bobot lama tetap (utk dekode CEK)
        log(f'SIMPAN {d}')
log(f'SELESAI langkah {a.langkah} · loss akhir {np.mean(rl[-10:]) if rl else float("nan"):.3f} · nan {nan}')
