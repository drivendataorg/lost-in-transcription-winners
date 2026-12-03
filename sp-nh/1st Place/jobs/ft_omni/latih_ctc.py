"""14 Sep: FINE-TUNE omniASR CTC-7B v2 (port HF Wav2Vec2ForCTC) = SISTEM KEDUA beda keluarga (CTC, tanpa loop/halusinasi) utk digabung ROVER/MBR dgn LLM-ASR.
Resep data = latih_encoder (dev fold per penutur ×oversample + replay slr92 2000 + AUG/AUG_EQ); LoRA r/alpha/sasaran sama; lm_head dilatih penuh (fp32). Loss CTC fp32, blank=0.
Eval fold: greedy CTC → terapkan → WER per dialek; hyp_ep<n>.tsv (format = latih_encoder). Gerbang ep0 (zero-shot) WER < 0,95 (port rusak → ≈1). Resume/skip-done: hyp_ep1 ada → lewati.
Pakai: latih_ctc.py --hf $LIT_DATA/hf_ctc7b --ds … --dev … --dev-meta … --out … --outk … --dev-fold 1/2 --fold-by speaker [--replay-n 2000 --oversample 5 --aug 0.8 --aug-eq 1 --r 32 --alpha 64 --sasaran …]"""
import argparse, os, sys, io, csv, json, time, math, random, collections
import numpy as np, torch, torch.nn.functional as F
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import latih_encoder as LE; from latih_encoder import pasang_lora, lora_state, teks_target, dekode_audio, augment, encoder_forward
from transformers import Wav2Vec2ForCTC
import sentencepiece as spm, jiwer, soundfile as sf, pyarrow.dataset as pds
from konvensi import terapkan; from score_official import normalize_text
def log(*a): print(time.strftime('[%H:%M:%S]'), *a, flush=True)
ap = argparse.ArgumentParser()
ap.add_argument('--hf', required=True); ap.add_argument('--ds', required=True); ap.add_argument('--dev', required=True); ap.add_argument('--dev-meta', required=True); ap.add_argument('--out', required=True); ap.add_argument('--outk', required=True)
ap.add_argument('--dev-fold', default='1/2'); ap.add_argument('--fold-by', default='speaker'); ap.add_argument('--oversample', type=int, default=5); ap.add_argument('--replay-n', type=int, default=2000); ap.add_argument('--min-cps', type=float, default=7.0); ap.add_argument('--max-cps', type=float, default=22.0)
ap.add_argument('--epochs', type=int, default=1); ap.add_argument('--lr-lora', type=float, default=2e-4); ap.add_argument('--lr-head', type=float, default=5e-5); ap.add_argument('--r', type=int, default=32); ap.add_argument('--alpha', type=int, default=64); ap.add_argument('--sasaran', default='q_proj,k_proj,v_proj,out_proj,feed_forward.intermediate_dense,feed_forward.output_dense')
ap.add_argument('--batch-detik', type=float, default=120.0); ap.add_argument('--batch-maks', type=int, default=8); ap.add_argument('--warmup', type=int, default=20); ap.add_argument('--clip', type=float, default=1.0); ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--aug', type=float, default=0.0); ap.add_argument('--aug-speed', type=float, default=0.12); ap.add_argument('--aug-eq', type=int, default=0); ap.add_argument('--eval-maks', type=int, default=0); ap.add_argument('--ep0-maks', type=float, default=0.95)
ap.add_argument('--init-dir', default='', help='29 Sep: dir tahap-1 (lora_best/head_best)'); ap.add_argument('--selaras', type=int, default=0, help='29 Sep: selaraskan teks replay slr92 (= SELARAS=1 resep v18)'); ap.add_argument('--replay-wsp', type=int, default=0, help='29 Sep: + N klip replay tetelancingo/WSP (nhi)')
ap.add_argument('--maks-latih', type=int, default=0, help='SMOKE: batasi jumlah klip latih (uji pipa 2 mnt)')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); os.makedirs(a.outk, exist_ok=True); torch.manual_seed(a.seed); random.seed(a.seed); dev = 'cuda'
if os.path.exists(os.path.join(a.outk, f'hyp_ep{a.epochs}.tsv')): log('skip-done: hyp akhir sudah ada'); sys.exit(0)
LE.AUG_EQ = int(a.aug_eq); LE.ELIPSIS = False; sasaran = [x for x in a.sasaran.split(',') if x]
sp = spm.SentencePieceProcessor(model_file=os.path.join(a.hf, 'omniASR_tokenizer_written_v2.model')); V = sp.get_piece_size(); assert V == 10288, V
LANGK = LE.LANGK
# ---- data (identik latih_encoder: dev + replay slr92) ----
dev_rows = list(csv.DictReader(open(a.dev_meta, encoding='utf-8'), delimiter='\t')); items = []
for r in dev_rows:
    k = os.path.splitext(r['audio_filename'])[0]; items.append(dict(nama=k, set='dev', lang=LANGK[r['language']], teks=teks_target(r['transcript'], terapkan), src=('wav', os.path.join(a.dev, k + '.wav')), bahasa=r['language']))
dset = pds.dataset(os.path.join(a.ds, 'version=0'), format='parquet', partitioning='hive'); kand = []
kand_w = []
if a.selaras: from konvensi_slr import selaraskan
for bt in dset.to_batches(columns=['text', 'audio_bytes', 'corpus', 'audio_size'], batch_size=512):
    teks = bt.column('text').to_pylist(); corp = bt.column('corpus').to_pylist(); siz = bt.column('audio_size').to_pylist()
    for j in range(bt.num_rows):
        if corp[j] == 'slr92' and len(kand) < a.replay_n * 3: tuj = kand
        elif corp[j] == 'tetelancingo' and len(kand_w) < a.replay_wsp * 3: tuj = kand_w
        else: continue
        tt = teks_target(teks[j], terapkan)
        if tt and a.selaras and corp[j] == 'slr92': tt = selaraskan(tt)
        dur = siz[j] / 16000
        if not tt or dur < 2 or dur > 30 or len(tt.split()) < 2 or not (a.min_cps <= len(tt) / dur <= a.max_cps): continue
        tuj.append((bt.column('audio_bytes')[j].values.to_numpy(zero_copy_only=False).astype(np.int8).tobytes(), tt, siz[j]))
    if len(kand) >= a.replay_n * 3 and len(kand_w) >= a.replay_wsp * 3: break
random.shuffle(kand); random.shuffle(kand_w)
rep = [dict(nama=f'rep{i}', set='replay', lang=LANGK['azz'], teks=tt, src=('pq', flac), n_samp=sz) for i, (flac, tt, sz) in enumerate(kand[:a.replay_n])]
rep += [dict(nama=f'repw{i}', set='replay', lang=LANGK['nhi'], teks=tt, src=('pq', flac), n_samp=sz) for i, (flac, tt, sz) in enumerate(kand_w[:a.replay_wsp])]
assert len(kand_w) >= a.replay_wsp or a.replay_wsp == 0 or len(kand_w) > 0, 'GAGAL-NYARING: replay WSP kosong'
log(f'SELARAS={a.selaras} replay wsp {min(len(kand_w), a.replay_wsp)} klip (kandidat {len(kand_w)})')
assert rep or a.replay_n == 0, 'GAGAL-NYARING: replay slr92 kosong'; log(f'replay slr92 {len(rep)} klip (kandidat {len(kand)})')
K, N = a.dev_fold.split('/'); N = int(N); kunci = 'convo_id' if a.fold_by == 'convo' else 'speaker'; byk = {}
for lg in sorted(set(r['language'] for r in dev_rows)):
    cv = sorted(set(r[kunci] for r in dev_rows if r['language'] == lg), key=lambda c: int(c) if c.isdigit() else c)
    for i, c in enumerate(cv): byk[(lg, c)] = 1 + i % N
fold_of = {os.path.splitext(r['audio_filename'])[0]: byk[(r['language'], r[kunci])] for r in dev_rows}
if K == 'all': dev_train = items; dev_eval = items
else: K = int(K); dev_train = [it for it in items if fold_of[it['nama']] != K]; dev_eval = [it for it in items if fold_of[it['nama']] == K]
if a.eval_maks: dev_eval = dev_eval[:a.eval_maks]
train = dev_train * a.oversample + rep; log(f'fold {a.dev_fold} by {a.fold_by}: dev latih {len(dev_train)} ×{a.oversample} + replay {len(rep)} = {len(train)} | eval {len(dev_eval)}')
if a.maks_latih: train = train[:a.maks_latih]; log(f'MAKS-LATIH (SMOKE): {len(train)} klip')
def audio(it): return dekode_audio(it, sf)
def durasi(it): return it['n_samp'] / 16000 if it['src'][0] == 'pq' else sf.info(it['src'][1]).frames / 16000
for it in train: it['dur'] = it.get('dur') or durasi(it)
toks = {it['nama']: sp.encode(it['teks']) for it in {it['nama']: it for it in train}.values()}
# ---- model ----
model = Wav2Vec2ForCTC.from_pretrained(a.hf, torch_dtype=torch.bfloat16); enc = model.wav2vec2; n_lora = pasang_lora(enc, a.r, a.alpha, sasaran); enc.to(dev); enc.gradient_checkpointing_enable(); enc.train()
head = model.lm_head.float().to(dev); head.train()
if a.init_dir:   # 29 Sep tuas D (dua tahap CTC): mulai dari LoRA+head tahap-1 (lora_best/head_best), gagal-nyaring bila kunci beda
    from safetensors.torch import load_file as _lf
    _st = _lf(os.path.join(a.init_dir, 'lora_best.safetensors')); _nab = sorted(k for k in enc.state_dict() if k.endswith('.A') or k.endswith('.B'))
    assert sorted(_st) == _nab, f'GAGAL-NYARING: init LoRA {len(_st)} vs {len(_nab)}'
    enc.load_state_dict({k: v.to(dev) for k, v in _st.items()}, strict=False); head.load_state_dict({k: v.to(dev) for k, v in _lf(os.path.join(a.init_dir, 'head_best.safetensors')).items()})
    log(f'INIT tahap-1 dari {a.init_dir}: LoRA {len(_st)} tensor + head')
for n_, p in enc.named_parameters(): p.requires_grad_(n_.endswith('.A') or n_.endswith('.B'))
lora_params = [p for n_, p in enc.named_parameters() if n_.endswith('.A') or n_.endswith('.B')]
log(f'CTC-7B: LoRA {n_lora} modul {sum(p.numel() for p in lora_params) / 1e6:.1f}M (r={a.r}) | lm_head {sum(p.numel() for p in head.parameters()) / 1e6:.1f}M fp32')
opt = torch.optim.AdamW([{'params': lora_params, 'weight_decay': 0.0, 'lr': a.lr_lora}, {'params': list(head.parameters()), 'weight_decay': 0.0, 'lr': a.lr_head}], betas=(0.9, 0.98), eps=1e-8, fused=True)
def greedy_ctc(h):
    ids = head(h.float()).argmax(-1).tolist(); out = []; prev = None
    for t in ids:
        if t != prev and t != 0: out.append(t)
        prev = t
    return out
def eval_fold(tag):
    enc.eval(); head.eval(); hyp = {}; t0 = time.time()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for i, it in enumerate(dev_eval):
            h = encoder_forward(enc, [audio(it)], dev, grad=False)[0]; t = greedy_ctc(h); hyp[it['nama']] = terapkan(sp.decode(t)) if t else ''
            if (i + 1) % 50 == 0: log(f'  eval {tag} {i + 1}/{len(dev_eval)}')
    g = collections.defaultdict(lambda: ([], []))
    for r in dev_rows:
        k = os.path.splitext(r['audio_filename'])[0]
        if k in hyp:
            for grp in ('SEMUA', r['language']): g[grp][0].append(normalize_text(r['transcript'])); g[grp][1].append(normalize_text(hyp[k]))
    wer = {grp: round(100 * jiwer.wer(x, y), 2) for grp, (x, y) in g.items()}
    with open(os.path.join(a.outk, f'hyp_{tag}.tsv'), 'w', encoding='utf-8') as o:
        for k, v in hyp.items(): o.write(f'{k}.mp3\t{v}\n')
    log(f'EVAL {tag}: WER {wer} | {time.time() - t0:.0f} s'); enc.train(); head.train(); return wer
metrics = {'ep0': eval_fold('ep0'), 'epochs': {}}; json.dump(metrics, open(os.path.join(a.out, 'metrics.json'), 'w'), indent=1)
assert metrics['ep0']['SEMUA'] < 100 * a.ep0_maks, f'GAGAL-NYARING: ep0 WER {metrics["ep0"]} ≥ {a.ep0_maks} (port CTC rusak?)'
def buat_batch(seed):
    srt = sorted(train, key=lambda it: it['dur']); batches = []; cur = []; mx = 0.0
    for it in srt:
        if cur and (max(mx, it['dur']) * (len(cur) + 1) > a.batch_detik or len(cur) >= a.batch_maks): batches.append(cur); cur = []; mx = 0.0
        cur.append(it); mx = max(mx, it['dur'])
    if cur: batches.append(cur)
    random.Random(seed).shuffle(batches); return batches
total_steps = len(buat_batch(0)) * a.epochs; base_lr = [g['lr'] for g in opt.param_groups]
def lr_scale(s): return s / max(1, a.warmup) if s < a.warmup else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - a.warmup) / max(1, total_steps - a.warmup))))
rng_aug = random.Random(a.seed + 7); step = 0; t0 = time.time(); best = 1e9; from safetensors.torch import save_file
for ep in range(a.epochs):
    batches = buat_batch(a.seed + ep); losses = []
    for bi, b in enumerate(batches):
        wavs = [augment(audio(it), rng_aug, a.aug_speed) if a.aug > 0 and rng_aug.random() < a.aug else audio(it) for it in b]
        with torch.autocast('cuda', dtype=torch.bfloat16): hs = encoder_forward(enc, wavs, dev, grad=True)
        T = max(h.shape[0] for h in hs); X = torch.zeros(len(b), T, hs[0].shape[1], device=dev, dtype=torch.float32)
        for i, h in enumerate(hs): X[i, :h.shape[0]] = h.float()
        lp = F.log_softmax(head(X), -1).transpose(0, 1)   # [T,B,V] fp32
        tg = [toks[it['nama']] for it in b]; tgt = torch.tensor([t for tt in tg for t in tt], device=dev); il = torch.tensor([h.shape[0] for h in hs], device=dev); tl = torch.tensor([len(tt) for tt in tg], device=dev)
        loss = F.ctc_loss(lp, tgt, il, tl, blank=0, reduction='mean', zero_infinity=True); loss.backward(); losses.append(loss.item())
        for g, blr in zip(opt.param_groups, base_lr): g['lr'] = blr * lr_scale(step)
        gn = torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']], a.clip); opt.step(); opt.zero_grad(set_to_none=True); step += 1
        if step % 10 == 0 or step == 1:
            el = time.time() - t0; log(f'DENYUT ep {ep + 1}/{a.epochs} batch {bi + 1}/{len(batches)} step {step}/{total_steps} loss {sum(losses[-10:]) / len(losses[-10:]):.4f} gn {gn:.2f} elapsed {el / 60:.1f} mnt ETA {(total_steps - step) * el / max(1, step) / 60:.0f} mnt')
        if not math.isfinite(loss.item()): log('LOSS NaN/inf → berhenti'); sys.exit(4)
    w = eval_fold(f'ep{ep + 1}'); metrics['epochs'][str(ep + 1)] = {'wer': w, 'loss': sum(losses) / max(1, len(losses))}
    save_file(lora_state(enc), os.path.join(a.out, 'lora_last.safetensors')); save_file({k: v.detach().to('cpu', torch.float32).contiguous() for k, v in head.state_dict().items()}, os.path.join(a.out, 'head_last.safetensors'))
    if w['SEMUA'] < best: best = w['SEMUA']; metrics['best'] = [ep + 1, best, w]; save_file(lora_state(enc), os.path.join(a.out, 'lora_best.safetensors')); save_file({k: v.detach().to('cpu', torch.float32).contiguous() for k, v in head.state_dict().items()}, os.path.join(a.out, 'head_best.safetensors'))
    json.dump(metrics, open(os.path.join(a.out, 'metrics.json'), 'w'), indent=1); log(f'EPOCH {ep + 1} selesai: loss {metrics["epochs"][str(ep + 1)]["loss"]:.4f} WER {w}')
json.dump({'r': a.r, 'alpha': a.alpha, 'sasaran': sasaran, 'jenis': 'ctc7b'}, open(os.path.join(a.out, 'lora.json'), 'w'))
print(f'CTC-SELESAI n={len(dev_eval)} ep0={metrics["ep0"]["SEMUA"]} best={metrics.get("best")}', flush=True)
