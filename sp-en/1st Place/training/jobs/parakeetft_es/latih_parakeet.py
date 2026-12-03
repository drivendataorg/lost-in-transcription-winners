#!/usr/bin/env python3
"""LATIH PARAKEET-FT (28 Sep) — nvidia/parakeet-tdt-0.6b-v3 (FastConformer + dekoder TDT, CC-BY-4.0) fine-tune PENUH di jendela Bangor non-VAL
(+ DS-3 sintetis) — data SAMA dgn Whisper-FT (bangun_whisper.py: 2–28 dtk, 48 sesi non-VAL ⇒ dev & VAL tetap bersih).
Tujuan: keluarga ke-4 berarsitektur TRANSDUSER (galat paling tak berkorelasi dgn Qwen/Whisper/Omni) yang KUAT (ZS 26,07 → FT), pola Whisper-FT (29 → 8,93).
Resep: AdamW lr --lr (bawaan 5e-5) betas 0,9/0,98 wd 1e-3, CosineAnnealing warmup --warmup, bf16-mixed, bs --bs × ga --ga (4×8 = 32), clip 1,0; SpecAugment bawaan model.
Atensi: rel-pos MHA FastConformer milik NeMo — flash_attention_2 TIDAK tersedia utk arsitektur ini (dicatat ke user).
Simpan .nemo di tiap langkah pada --cek (2 checkpoint ⇒ aturan simpan-2). DENYUT tiap 10 langkah (loss). Tanpa fallback senyap.
Pakai: latih_parakeet.py --data a.jsonl[,b.jsonl] --out DIR --langkah 500 --cek 250,500 [--smoke]"""
import argparse, json, math, os, time
ap = argparse.ArgumentParser()
ap.add_argument('--model', default='nvidia/parakeet-tdt-0.6b-v3'); ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--langkah', type=int, default=500); ap.add_argument('--cek', default='250,500'); ap.add_argument('--lr', type=float, default=5e-5)
ap.add_argument('--warmup', type=int, default=50); ap.add_argument('--bs', type=int, default=4); ap.add_argument('--ga', type=int, default=8)   # 28 Sep 1039pk OOM (bs16: joint TDT B×T×U×8198 > 95 GB) ⇒ 4×8 = efektif 32 sama
ap.add_argument('--presisi', default='bf16-mixed'); ap.add_argument('--seed', type=int, default=-1); ap.add_argument('--maks_dur', type=float, default=29.9); ap.add_argument('--smoke', action='store_true')
a = ap.parse_args()
import torch, lightning.pytorch as pl
from omegaconf import OmegaConf
from nemo.collections.asr.models import ASRModel
if a.seed >= 0: pl.seed_everything(a.seed, workers=True)   # 28 Sep: ukur derau benih (bawaan -1 = perilaku r1: tanpa seed eksplisit)
t0 = time.time(); log = lambda *x: print(f'[{time.time()-t0:7.0f}s]', *x, flush=True)
os.makedirs(a.out, exist_ok=True)
# manifest NeMo {audio_filepath, duration, text}
rows = [r for p in a.data.split(',') for r in map(json.loads, open(p, encoding='utf-8')) if 0.5 <= r.get('duration', 0) <= a.maks_dur and r.get('ref', '').strip()]
assert len(rows) >= (2 if a.smoke else 1000), f'data latih kurang: {len(rows)}'
hil = [r['audio'] for r in rows if not (os.path.exists(r['audio']) and os.path.getsize(r['audio']) > 0)]
assert not hil, f'wav hilang/0 bita: {len(hil)}'
man = os.path.join(a.out, 'manifest_latih.json')
with open(man, 'w', encoding='utf-8') as fo:
    for r in rows: fo.write(json.dumps({'audio_filepath': r['audio'], 'duration': r['duration'], 'text': ' '.join(r['ref'].split())}, ensure_ascii=False) + '\n')
log(f'data latih {len(rows)} baris · {sum(r["duration"] for r in rows)/3600:.1f} jam · sintetis {sum(1 for r in rows if r.get("tag") == "syn")}')
CEK = sorted({int(x) for x in a.cek.split(',')})
assert CEK and CEK[-1] == a.langkah, f'--cek harus berakhir di --langkah ({CEK} vs {a.langkah})'
m = ASRModel.from_pretrained(a.model, map_location='cpu')
log(f'model {a.model} · kelas {type(m).__name__} · param {sum(p.numel() for p in m.parameters())/1e6:.0f} M')


class Denyut(pl.Callback):
    def __init__(s): s.rl = []; s.simpan = set()
    def on_train_batch_end(s, tr, pm, out, batch, bi):
        L = out['loss'] if isinstance(out, dict) else out
        if L is not None:
            v = float(L.detach()); assert math.isfinite(v) or len(s.rl) > 20, f'loss tak hingga di awal: {v}'
            s.rl.append(v)
            if len(s.rl) == 1: log(f'loss langkah pertama {v:.3f}')
        g = tr.global_step
        if g and g % 10 == 0 and (bi + 1) % a.ga == 0 and s.rl:
            log(f'DENYUT langkah {g}/{a.langkah} loss {sum(s.rl[-10*a.ga:])/len(s.rl[-10*a.ga:]):.3f} lr {tr.optimizers[0].param_groups[0]["lr"]:.2e}')
        if g in CEK and g not in s.simpan and (bi + 1) % a.ga == 0:
            s.simpan.add(g); d = os.path.join(a.out, f'langkah_{g}.nemo'); pm.save_to(d); log(f'SIMPAN {d} ({os.path.getsize(d)/1e9:.2f} GB)')


tr = pl.Trainer(devices=1, accelerator='gpu', max_steps=a.langkah, precision=a.presisi, logger=False, enable_checkpointing=False,
                accumulate_grad_batches=a.ga, gradient_clip_val=1.0, limit_val_batches=0, num_sanity_val_steps=0, enable_progress_bar=False,
                log_every_n_steps=10, callbacks=[Denyut()])
m.set_trainer(tr)
# 28 Sep: NeMo mencetak contoh reference/predicted (teks transkrip) ke log saat latih ⇒ DIMATIKAN (aturan: log tak boleh memuat teks transkrip)
if hasattr(m, 'wer') and hasattr(m.wer, 'log_prediction'): m.wer.log_prediction = False
m.setup_training_data(OmegaConf.create({'manifest_filepath': man, 'sample_rate': 16000, 'batch_size': a.bs, 'shuffle': True, 'num_workers': 8,
                                         'pin_memory': True, 'max_duration': a.maks_dur + 0.1, 'min_duration': 0.5, 'trim_silence': False, 'use_start_end_token': False}))
m.setup_optimization(OmegaConf.create({'name': 'adamw', 'lr': a.lr, 'betas': [0.9, 0.98], 'weight_decay': 1e-3,
                                       'sched': {'name': 'CosineAnnealing', 'warmup_steps': a.warmup, 'min_lr': 1e-6}}))
m.train()
tr.fit(m)
ada = [c for c in CEK if os.path.exists(os.path.join(a.out, f'langkah_{c}.nemo'))]
if a.langkah not in ada:   # langkah terakhir: callback bisa kelewat bila global_step berhenti tepat sebelum hook → simpan eksplisit
    m.save_to(os.path.join(a.out, f'langkah_{a.langkah}.nemo')); ada.append(a.langkah); log(f'SIMPAN akhir langkah_{a.langkah}.nemo')
assert set(CEK) <= set(ada), f'checkpoint hilang: harap {CEK} ada {ada}'
log(f'SELESAI langkah {tr.global_step} · checkpoint {sorted(ada)}')
