#!/usr/bin/env python3
"""latih_omni7b_jv.py — v23 LENGAN A (27 Sep 2026; izin user "ok go"; rancangan docs/V23-RANCANGAN-20260927.md §4A):
omniASR-LLM-7B v2 (port HF murni v2/jobs/port_omni3b/omni_hf.py) di-LoRA pada data Jawa INTI B (manifest omni_latih 52.025 baris 120 jam, TANPA dev).
Resep = resep TERVALIDASI track Nahuatl (akun sama; latih_encoder.py v13–v16: encoder wav2vec2 7B bf16 BEKU + LoRA r32/α64 pada q/k/v/out + FFN, lr 2e-4;
decoder dilatih penuh fp32 lr 1e-5; autocast bf16; gradient checkpointing; batch menurut total detik). Helper DIAMBIL dari salinan apa adanya
(latih_encoder.py, latih_decoder.py, dekode.py di folder ini) — bukan ditulis ulang. LID per baris: tag Javanese/None → jav_Latn 623, Indonesian → ind_Latn 601
(tabel resmi omnilingual-asr 0.2.0, sama dgn kemas_v14.sh). Target = 'ref' mentah (gaya rujukan; sama dgn SFT Omni inti B).
GERBANG (pra-registrasi V23 §5 lengan A): eval-0 ZS pada 20 klip dev → SMOKE N langkah: rerata loss 5 terakhir < 5 pertama, lalu WER 20 klip < ZS (rc 3/4 bila gagal).
Evaluasi akhir: greedy dev 372 (bersih: dev tak pernah dilatih). Resume: state.pt tiap --ckpt-mnt menit (+ posisi batch & RNG). DENYUT tiap 10 langkah.
Keluaran --out: lora.safetensors (A/B fp32) · decoder.safetensors (bf16) · lora.json · metrics.json · hyp_dev_<tag>.jsonl
Pakai: latih_omni7b_jv.py --omni DIR --spm MODEL --manifest omni_latih.jsonl --dev dev_all.jsonl --dev-wav DIR --out DIR [--porsi jatengsin3:0.5] [--tiny]"""
import argparse, json, math, os, random, sys, time, collections
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'port_omni3b')); sys.path.insert(0, os.path.join(HERE, '..', 'latih'))
from latih_encoder import pasang_lora, lora_state, encoder_forward, LoRALinear   # salinan apa adanya dari track-nahuatl/jobs/ft_omni
from latih_decoder import DecoderOnly, muat_decoder
import dekode
LID = {'jav_Latn': 623, 'ind_Latn': 601}
def log(*a): print(time.strftime('[%H:%M:%S]'), *a, flush=True)

def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1): cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--omni'); ap.add_argument('--spm'); ap.add_argument('--manifest'); ap.add_argument('--dev'); ap.add_argument('--dev-wav'); ap.add_argument('--out', required=True)
    ap.add_argument('--r', type=int, default=32); ap.add_argument('--alpha', type=int, default=64)
    ap.add_argument('--sasaran', default='q_proj,k_proj,v_proj,out_proj,feed_forward.intermediate_dense,feed_forward.output_dense')
    ap.add_argument('--lr-lora', type=float, default=2e-4); ap.add_argument('--lr-dec', type=float, default=1e-5)
    # 27 Sep: 240/16 OOM di H100 80 GB (20260927T1311a7) → 120/8 = resep nah v7 (komentar di baris SENDIRI: komentar di tengah baris pernah menelan --warmup)
    ap.add_argument('--batch-detik', type=float, default=120.0); ap.add_argument('--batch-maks', type=int, default=8); ap.add_argument('--warmup', type=int, default=50)
    ap.add_argument('--clip', type=float, default=1.0); ap.add_argument('--seed', type=int, default=20260927)
    ap.add_argument('--porsi', default='', help='subsampel per sumber, mis. "jatengsin3:0.5" (sisanya utuh); acak berbenih')
    ap.add_argument('--dur-min', type=float, default=1.0); ap.add_argument('--dur-maks', type=float, default=30.0)
    ap.add_argument('--smoke-steps', type=int, default=50); ap.add_argument('--eval-smoke', type=int, default=20); ap.add_argument('--ckpt-mnt', type=float, default=10.0)
    ap.add_argument('--tiny', action='store_true', help='uji lokal CPU: model acak kecil + audio sintetis (alur, gerbang, resume, simpan)')
    # 28 Sep (tahap s2 7B-jv, pola s2 inti Omni): --s2 = manifest BOLEH memuat dev (fold latih) + gerbang smoke 'tidak rusak'; --epoch N = N lintasan acak berbenih (1 = perilaku lama persis)
    ap.add_argument('--s2', action='store_true', help='tahap s2: izinkan baris dev di manifest (fold latih); gerbang smoke WER = tidak rusak (≤ ZS+2), bukan wajib membaik')
    ap.add_argument('--epoch', type=int, default=1, help='jumlah epoch (batch tiap epoch diacak dgn benih seed+e; 1 = identik perilaku lama)')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); random.seed(a.seed); torch.manual_seed(a.seed); np.random.seed(a.seed % (2 ** 32))
    dev = 'cuda' if torch.cuda.is_available() and not a.tiny else 'cpu'
    import soundfile as sf
    if a.tiny:
        from transformers import Wav2Vec2Config, Wav2Vec2Model
        cfg = dict(encoder=dict(dim=32, layers=2, heads=4, ffn=64), decoder=dict(dim=32, ffn=48, layers=2, heads=4, kv_heads=4), vocab=40, n_special=1, n_langs=700,
                   lid_marker=40, bos=0, eos=2, pad=1)
        enc = Wav2Vec2Model(Wav2Vec2Config(hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64, conv_dim=[8] * 7, conv_kernel=[10, 3, 3, 3, 3, 2, 2],
                                           conv_stride=[5, 2, 2, 2, 2, 2, 2], feat_extract_norm='layer', do_stable_layer_norm=True, layerdrop=0.0, vocab_size=32))
        m = DecoderOnly(cfg)
        class SP:
            def encode(self, t): return [5 + (ord(c) % 30) for c in t][:40]
            def decode(self, toks): return ''.join(chr(97 + (t % 26)) for t in toks)
        sp = SP(); rng0 = np.random.RandomState(1)
        rows = [dict(id=f'tr{i}', sumber=('jatengsin3' if i % 2 else 'jember'), audio=None, ref='a b c', duration=1000 * (1 + i % 3), tag=('Javanese' if i % 3 else 'Indonesian')) for i in range(40)]
        devrows = [dict(id=f'dv{i}', ref='a b', duration=2000) for i in range(24)]
        def audio(it): return rng0.randn(int(16000 * it['dur'])).astype(np.float32)
    else:
        import sentencepiece as spm
        from omni_hf import muat
        cfg = json.load(open(os.path.join(a.omni, 'omni_config.json'))); assert cfg['n_langs'] == 1694, cfg['n_langs']
        sp = spm.SentencePieceProcessor(model_file=a.spm); assert sp.get_piece_size() == cfg['vocab'], (sp.get_piece_size(), cfg['vocab'])
        full = muat(a.omni, 'cpu', torch.bfloat16); enc = full.encoder; del full
        m = muat_decoder(a.omni, cfg)
        if os.environ.get('OMNI_ATTN'):   # 27 Sep: aturan user FA2; dekoder head dim 512 → sdpa (izin user "selain fa2 boleh dipakai jika memang harus"), lihat omni_hf.atensi_untuk
            from omni_hf import atensi_untuk
            m.decoder.config._attn_implementation = atensi_untuk(os.environ['OMNI_ATTN'], m.decoder.config, 'decoder')
        log(f"atensi: encoder {enc.config._attn_implementation} · decoder {m.decoder.config._attn_implementation} (OMNI_ATTN={os.environ.get('OMNI_ATTN', '')!r})")
        if os.environ.get('OMNI_ATTN') == 'flash_attention_2':   # encoder WAJIB FA2; dekoder FA2 kecuali head dim > 256
            hd_dec = m.decoder.config.hidden_size // m.decoder.config.num_attention_heads
            assert enc.config._attn_implementation == 'flash_attention_2', 'GAGAL-NYARING: encoder bukan FA2'
            assert m.decoder.config._attn_implementation == ('sdpa' if hd_dec > 256 else 'flash_attention_2'), 'GAGAL-NYARING: atensi dekoder tak sesuai aturan'
        rows = [json.loads(l) for l in open(a.manifest, encoding='utf-8') if l.strip()]
        if not a.s2: assert not any(r['sumber'] == 'dev' or '/wav/dev/' in r['audio'] for r in rows), 'GAGAL-NYARING: manifest latih memuat dev'
        else: log(f"s2: manifest memuat {sum(r['sumber'] == 'dev' for r in rows)} baris dev (fold latih) dari {len(rows)}")
        devrows = [json.loads(l) for l in open(a.dev, encoding='utf-8') if l.strip()]
        def audio(it):
            w, sr = sf.read(it['wav'], dtype='float32'); assert sr == 16000, (it['wav'], sr)
            return w if w.ndim == 1 else w.mean(1)
    # ---- data latih (subsampel per sumber berbenih) ----
    porsi = {k: float(v) for k, v in (x.split(':') for x in a.porsi.split(',') if x)}
    rng_d = random.Random(a.seed); items = []
    for r in rows:
        dur = r['duration'] / 1000.0
        if not (a.dur_min <= dur <= a.dur_maks) or not r.get('ref', '').strip(): continue
        if r['sumber'] in porsi and rng_d.random() >= porsi[r['sumber']]: continue
        items.append(dict(nama=r['id'], wav=r['audio'], teks=r['ref'].strip(), lang=LID['ind_Latn'] if r.get('tag') == 'Indonesian' else LID['jav_Latn'], dur=dur, sumber=r['sumber']))
    jam = collections.Counter(); [jam.update({it['sumber']: it['dur'] / 3600}) for it in items]
    log(f"data latih {len(items)} klip {sum(jam.values()):.1f} jam · per sumber {({k: round(v, 1) for k, v in jam.items()})} · LID {dict(collections.Counter(it['lang'] for it in items))}")
    dev_items = [dict(nama=r['id'], wav=os.path.join(a.dev_wav or '', r['id'] + '.wav'), teks=r['ref'], lang=LID['jav_Latn'], dur=r.get('duration', 2000) / 1000.0) for r in devrows]
    if not a.tiny:
        hilang = [it['wav'] for it in items[:200] + dev_items if not os.path.exists(it['wav'])]; assert not hilang, f'GAGAL-NYARING: wav tak ada, mis. {hilang[:3]}'
    toks = {it['nama']: sp.encode(it['teks']) for it in items}
    # ---- model ----
    n_lora = pasang_lora(enc, a.r, a.alpha, [x for x in a.sasaran.split(',') if x]); enc.to(dev)
    enc.gradient_checkpointing_enable()   # juga di --tiny: jalur yang SAMA teruji di CPU sebelum GPU
    m.decoder.gradient_checkpointing_enable(); m.decoder.config.use_cache = False   # 27 Sep: dekoder 1,32 M param tanpa checkpointing ikut membuat OOM (20260927T1311a7)
    for n_, p in enc.named_parameters(): p.requires_grad_(n_.endswith('.A') or n_.endswith('.B'))
    lora_params = [p for n_, p in enc.named_parameters() if n_.endswith('.A') or n_.endswith('.B')]
    m = m.to(dev).float(); enc.train(); m.train()
    dec_decay, dec_nodecay = [], []
    for n_, p in m.named_parameters(): (dec_nodecay if (p.ndim < 2 or 'embed' in n_ or 'norm' in n_) else dec_decay).append(p)
    opt = torch.optim.AdamW([{'params': dec_decay, 'weight_decay': 0.01, 'lr': a.lr_dec}, {'params': dec_nodecay, 'weight_decay': 0.0, 'lr': a.lr_dec},
                             {'params': lora_params, 'weight_decay': 0.0, 'lr': a.lr_lora}], betas=(0.9, 0.98))
    log(f'LoRA {n_lora} modul {sum(p.numel() for p in lora_params) / 1e6:.1f}M param (r {a.r} α {a.alpha}) · decoder {sum(p.numel() for p in m.parameters()) / 1e6:.0f}M · perangkat {dev}')
    def buat_batch(seed):
        srt = sorted(items, key=lambda it: it['dur']); batches = []; cur = []; mx = 0.0
        for it in srt:
            if cur and (max(mx, it['dur']) * (len(cur) + 1) > a.batch_detik or len(cur) >= a.batch_maks): batches.append(cur); cur = []; mx = 0.0
            cur.append(it); mx = max(mx, it['dur'])
        if cur: batches.append(cur)
        random.Random(seed).shuffle(batches); return batches
    batches = [b for e in range(a.epoch) for b in buat_batch(a.seed + e)]; total = len(batches)   # epoch 1 → buat_batch(a.seed) persis seperti dulu
    def lr_scale(s): return s / max(1, a.warmup) if s < a.warmup else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - a.warmup) / max(1, total - a.warmup))))
    base_lr = [g['lr'] for g in opt.param_groups]
    def evaluasi(tag, daftar):
        enc.eval(); m.eval(); E = N = 0; t0 = time.time()
        with open(os.path.join(a.out, f'hyp_dev_{tag}.jsonl'), 'w', encoding='utf-8') as fo, torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=(dev == 'cuda')):
            for it in daftar:
                w = audio(it); h = encoder_forward(enc, [w], dev, grad=False)[0]; pre = m.prefix(h, it['lang'] % cfg['n_langs'])[None]
                t, _ = dekode.greedy(m, pre, min(1024, int(60 + 24 * (len(w) / 16000)))); hyp = sp.decode(t) if t else ''
                E += lev(hyp.lower().split(), it['teks'].lower().split()); N += len(it['teks'].split())
                fo.write(json.dumps({'id': it['nama'], 'hyp': hyp}, ensure_ascii=False) + '\n')
        enc.train(); m.train(); wer = 100 * E / max(N, 1); log(f'EVAL {tag}: {len(daftar)} klip · WER kasar (lower, tanpa normalizer resmi) {wer:.2f} · {time.time() - t0:.0f} dtk'); return wer
    # ---- resume ----
    st_p = os.path.join(a.out, 'state.pt'); step = 0; nb0 = 0; losses = []; metrics = {}
    if os.path.exists(st_p):
        st = torch.load(st_p, map_location='cpu', weights_only=False)
        enc.load_state_dict({k: v.to(dev) for k, v in st['lora'].items()}, strict=False); m.load_state_dict(st['decoder']); opt.load_state_dict(st['opt'])
        step, nb0, losses, metrics = st['step'], st['next_batch'], st['losses'], st['metrics']
        torch.set_rng_state(st['torch_rng']); random.setstate(st['py_rng'])
        log(f'RESUME dari state.pt: step {step} batch berikut {nb0}/{total}')
    else:
        metrics['zs20'] = evaluasi('zs20', dev_items[:a.eval_smoke])
    def simpan_state(nb):
        st = dict(lora=lora_state(enc), decoder={k: v.detach().cpu() for k, v in m.state_dict().items()}, opt=opt.state_dict(), step=step, next_batch=nb,
                  losses=losses, metrics=metrics, torch_rng=torch.get_rng_state(), py_rng=random.getstate())
        torch.save(st, st_p + '.tmp'); os.replace(st_p + '.tmp', st_p); log(f'CHECKPOINT step {step} batch {nb}/{total}')
    t0 = time.time(); t_ckpt = time.time()
    log(f'MULAI latih: {total} batch ({a.epoch} epoch{" · s2" if a.s2 else ""}) · warmup {a.warmup} · lr LoRA {a.lr_lora} dec {a.lr_dec}')
    for bi in range(nb0, total):
        b = batches[bi]
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(dev == 'cuda')):
            hs = encoder_forward(enc, [audio(it) for it in b], dev, grad=True)
            loss, ntk = m.loss_batch([(h, it['lang'] % cfg['n_langs'], toks[it['nama']]) for h, it in zip(hs, b)])
        if not math.isfinite(loss.item()): log('LOSS NaN/inf → berhenti'); sys.exit(5)
        loss.backward(); losses.append(loss.item())
        for g, blr in zip(opt.param_groups, base_lr): g['lr'] = blr * lr_scale(step)
        gn = torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']], a.clip); opt.step(); opt.zero_grad(set_to_none=True); step += 1
        if step % 10 == 0 or step == 1:
            el = time.time() - t0; laju = (bi + 1 - nb0) / max(el, 1e-6)
            log(f'DENYUT step {step}/{total} loss {sum(losses[-10:]) / len(losses[-10:]):.4f} gn {float(gn):.2f} lr×{lr_scale(step):.3f} · {el / 60:.1f} mnt · ETA {(total - bi - 1) / max(laju, 1e-9) / 60:.0f} mnt')
        if step == a.smoke_steps and 'smoke' not in metrics:
            l5a, l5b = sum(losses[:5]) / len(losses[:5]), sum(losses[-5:]) / len(losses[-5:])   # rerata SEBENARNYA (smoke ≥10 langkah agar dua jendela tak bertumpuk)
            assert a.smoke_steps >= 10, 'GAGAL-NYARING: --smoke-steps < 10 membuat jendela loss awal & akhir bertumpuk'
            w = evaluasi('smoke', dev_items[:a.eval_smoke]); metrics['smoke'] = dict(loss_awal=l5a, loss_akhir=l5b, wer20=w, zs20=metrics['zs20'])
            log(f"GERBANG SMOKE: loss {l5a:.4f} → {l5b:.4f} · WER20 {w:.2f} vs ZS {metrics['zs20']:.2f}")
            # 28 Sep (insiden 18o7s2 fold 5: s2 dari model konvergen, lr kecil, 78 klip → loss 10 langkah naik-turun oleh urutan batch; 0,164→0,175 = gagal PALSU):
            # s2 → gerbang loss = TIDAK DIVERGEN (< 1,5× awal); tahap-1 tetap wajib turun
            lulus_loss = (l5b < 1.5 * l5a) if a.s2 else (l5b < l5a)
            if not lulus_loss: log('GERBANG SMOKE GAGAL: loss ' + ('divergen (> 1,5× awal)' if a.s2 else 'tidak turun')); sys.exit(3)
            lulus_wer = (w <= metrics['zs20'] + 2.0) if a.s2 else (w < metrics['zs20'])   # s2: 10 langkah lr kecil ≈ tak berubah → gerbang = tidak rusak
            if not lulus_wer and not a.tiny: log('GERBANG SMOKE GAGAL: WER 20 klip ' + ('rusak (> awal + 2)' if a.s2 else 'tidak lebih baik dari ZS')); sys.exit(4)
            simpan_state(bi + 1)
        if time.time() - t_ckpt >= a.ckpt_mnt * 60: simpan_state(bi + 1); t_ckpt = time.time()
    from safetensors.torch import save_file
    save_file(lora_state(enc), os.path.join(a.out, 'lora.safetensors'))
    save_file({k: v.detach().to('cpu', torch.bfloat16).contiguous() for k, v in m.state_dict().items()}, os.path.join(a.out, 'decoder.safetensors'))
    json.dump({'r': a.r, 'alpha': a.alpha, 'sasaran': a.sasaran.split(','), 'lid': LID}, open(os.path.join(a.out, 'lora.json'), 'w'))
    metrics['akhir_dev'] = evaluasi('akhir', dev_items); metrics['loss_rerata'] = sum(losses) / max(1, len(losses)); metrics['langkah'] = step
    json.dump(metrics, open(os.path.join(a.out, 'metrics.json'), 'w'), indent=1)
    log(f"LATIH-SELESAI langkah {step} · WER dev372 kasar {metrics['akhir_dev']:.2f} · ZS20 {metrics['zs20']:.2f} · smoke {metrics.get('smoke')}")

if __name__ == '__main__': main()
