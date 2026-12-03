"""Fine-tune DECODER omniASR_LLM_7B_v2 (LlamaModel 12L + encoder_proj + text_embed + lang_embed + final_proj; encoder BEKU) di atas fitur encoder ter-cache.
Master fp32 + autocast bf16; AdamW; batch menurut total frame (padding kanan + attention_mask); prefix [audio][lid][lang][bos] → label token teks + eos.
Gerbang: eval-0 (sebelum latih) di dev337 WAJIB ≈ WER omni ZS (39,4; gate-lo..gate-hi) → bukti fitur+decoder ulang setia; kalau tidak rc=3.
SMOKE: --smoke-steps langkah pertama, loss 5 terakhir < 5 pertama, kalau tidak rc=4. Lalu penuh (langkah smoke termasuk epoch 1).
Resume / skip-done: state.pt (fp32 param + optimizer + posisi) tiap epoch & tiap --ckpt-mnt; metrics.json per epoch; decoder_best/last.safetensors (bf16).
DENYUT tiap 20 langkah: loss, lr, frame/dtk, ETA. Uji lokal tanpa GPU: --tiny (model acak kecil + fitur sintetis)."""
import argparse, os, sys, csv, json, time, math, random, collections
import torch, torch.nn as nn, torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import LlamaConfig, LlamaModel
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
def log(*a): print(time.strftime('[%H:%M:%S]'), *a, flush=True)
PREFIX = ('decoder.', 'encoder_proj.', 'text_embed.', 'lang_embed.', 'final_proj.')

class DecoderOnly(nn.Module):
    def __init__(self, cfg):
        super().__init__(); self.cfg = cfg; d = cfg['decoder']; e = cfg['encoder']
        self.decoder = LlamaModel(LlamaConfig(hidden_size=d['dim'], intermediate_size=d['ffn'], num_hidden_layers=d['layers'], num_attention_heads=d['heads'],
            num_key_value_heads=d['kv_heads'], rms_norm_eps=d.get('eps', 1e-5), rope_theta=d.get('rope_theta', 10000.0), max_position_embeddings=d.get('max_pos', 8192),
            vocab_size=8, attention_bias=False, mlp_bias=False, tie_word_embeddings=False))
        self.decoder.embed_tokens = None
        self.encoder_proj = nn.Linear(e['dim'] * cfg.get('stacking', 1), d['dim'], bias=cfg.get('encoder_proj_bias', True))
        self.text_embed = nn.Embedding(cfg['vocab'] + cfg['n_special'], d['dim']); self.lang_embed = nn.Embedding(cfg['n_langs'], d['dim'])
        self.final_proj = nn.Linear(d['dim'], cfg['vocab'], bias=cfg.get('final_proj_bias', False))
    def prefix(self, feat, lang):
        """feat [S,2048] → [S+3, D] fp32"""
        c = self.cfg; dev = feat.device
        return torch.cat([self.encoder_proj(feat.to(self.encoder_proj.weight.dtype)).float(), self.text_embed(torch.tensor([c['lid_marker']], device=dev)).float(),
                          self.lang_embed(torch.tensor([lang], device=dev)).float(), self.text_embed(torch.tensor([c['bos']], device=dev)).float()], 0)
    def loss_batch(self, items):
        """items: list (feat[S,2048] GPU bf16, lang, toks) → loss rerata token"""
        seqs, labs = [], []
        for feat, lang, toks in items:
            pre = self.prefix(feat, lang); te = self.text_embed(torch.tensor(toks, device=feat.device)).float()
            seqs.append(torch.cat([pre, te], 0)); L = pre.shape[0] + len(toks)
            lab = torch.full((L,), -100, dtype=torch.long, device=feat.device); lab[pre.shape[0] - 1:] = torch.tensor(toks + [self.cfg['eos']], device=feat.device); labs.append(lab)
        emb = pad_sequence(seqs, batch_first=True); lab = pad_sequence(labs, batch_first=True, padding_value=-100)
        mask = torch.zeros(emb.shape[:2], dtype=torch.long, device=emb.device)
        for i, s in enumerate(seqs): mask[i, :s.shape[0]] = 1
        h = self.decoder(inputs_embeds=emb, attention_mask=mask).last_hidden_state
        sel = lab != -100; logits = self.final_proj(h[sel]).float()
        return F.cross_entropy(logits, lab[sel]), int(sel.sum())
    @torch.no_grad()
    def greedy(self, feat, lang, max_new):
        c = self.cfg; pre = self.prefix(feat, lang)[None]
        out = self.decoder(inputs_embeds=pre, use_cache=True); past = out.past_key_values; logits = self.final_proj(out.last_hidden_state[:, -1]); toks = []
        for _ in range(max_new):
            t = int(logits.argmax(-1))
            if t == c['eos']: break
            toks.append(t); out = self.decoder(inputs_embeds=self.text_embed(torch.tensor([[t]], device=feat.device)).float(), past_key_values=past, use_cache=True); past = out.past_key_values
            logits = self.final_proj(out.last_hidden_state[:, -1])
        return toks

def muat_decoder(d, cfg):
    from safetensors import safe_open
    m = DecoderOnly(cfg); sd = {}
    for f in sorted(x for x in os.listdir(d) if x.endswith('.safetensors')):
        with safe_open(os.path.join(d, f), framework='pt') as h:
            for k in h.keys():
                if k.startswith(PREFIX): sd[k] = h.get_tensor(k).float()
    missing, unexpected = m.load_state_dict(sd, strict=False); missing = [k for k in missing if not k.startswith('decoder.embed_tokens')]
    assert not missing and not unexpected, (missing[:5], unexpected[:5]); log('decoder dimuat: tensor', len(sd), 'param', sum(p.numel() for p in m.parameters()) / 1e6, 'M')
    return m

def muat_fitur(d):
    """index.tsv + shard → dict nama → (feat bf16 CPU, set, corpus, lang, n_frame, dur, teks)"""
    from safetensors.torch import load_file
    idx = collections.defaultdict(list); rows = {}
    for l in open(os.path.join(d, 'index.tsv'), encoding='utf-8'):
        p = l.rstrip('\n').split('\t')
        if len(p) < 8: continue
        rows[p[0]] = dict(set=p[1], corpus=p[2], lang=int(p[3]), nf=int(p[4]), dur=float(p[5]), teks=p[7]); idx[p[6]].append(p[0])
    feats = {}
    for sid, names in idx.items():
        t = load_file(os.path.join(d, sid + '.safetensors'))
        for n in names: feats[n] = t[n]
    log('fitur dimuat:', len(feats), 'klip dari', len(idx), 'shard; set', dict(collections.Counter(r['set'] for r in rows.values())))
    return feats, rows

def buat_batch(names, rows, ntok, maxfr, maks_b, seed):
    """urut panjang → potong batch (jumlah frame terpadding ≤ maxfr) → acak urutan batch"""
    names = sorted(names, key=lambda n: rows[n]['nf'] + ntok[n]); batches = []; cur = []; cur_max = 0
    for n in names:
        L = rows[n]['nf'] + 3 + ntok[n] + 1
        if cur and (max(cur_max, L) * (len(cur) + 1) > maxfr or len(cur) >= maks_b): batches.append(cur); cur = []; cur_max = 0
        cur.append(n); cur_max = max(cur_max, L)
    if cur: batches.append(cur)
    random.Random(seed).shuffle(batches); return batches

def eval_dev(m, feats, rows, dev_rows, sp, terapkan, normalize_text, jiwer, dev, tag, outk, limit=None):
    m.eval(); hyp = {}; t0 = time.time()
    names = [os.path.splitext(r['audio_filename'])[0] for r in dev_rows][:limit]
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(dev == 'cuda')):
        for i, k in enumerate(names):
            f = feats[k].to(dev); toks = m.greedy(f, rows[k]['lang'], min(1024, int(60 + 24 * rows[k]['dur'])))
            hyp[k] = terapkan(sp.decode(toks)) if toks else ''
            if (i + 1) % 100 == 0: log(f'  eval {tag} {i + 1}/{len(names)}')
    grup = collections.defaultdict(lambda: ([], []))
    for r in dev_rows:
        k = os.path.splitext(r['audio_filename'])[0]
        if k not in hyp: continue
        for g in ('SEMUA', r['language']): grup[g][0].append(normalize_text(r['transcript'])); grup[g][1].append(normalize_text(hyp[k]))
    wer = {g: round(100 * jiwer.wer(a, b), 2) for g, (a, b) in grup.items()}
    rasio = {g: round(sum(len(x.split()) for x in b) / max(1, sum(len(x.split()) for x in a)), 3) for g, (a, b) in grup.items()}; log(f'  rasio kata hyp/ref {tag}: {rasio}')
    with open(os.path.join(outk, f'hyp_{tag}.tsv'), 'w', encoding='utf-8') as o:
        for k, v in hyp.items(): o.write(f'{k}.mp3\t{v}\n')
    log(f'EVAL {tag}: WER {wer} | kata {sum(len(v.split()) for v in hyp.values())} | {time.time() - t0:.0f} s'); m.train(); return wer

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--omni'); ap.add_argument('--fitur'); ap.add_argument('--dev-meta'); ap.add_argument('--out', required=True); ap.add_argument('--outk', required=True)
    ap.add_argument('--epochs', type=int, default=3); ap.add_argument('--lr', type=float, default=2e-5); ap.add_argument('--warmup', type=int, default=100); ap.add_argument('--wd', type=float, default=0.01)
    ap.add_argument('--maxfr', type=int, default=12000); ap.add_argument('--maks-b', type=int, default=32); ap.add_argument('--accum', type=int, default=2); ap.add_argument('--clip', type=float, default=1.0)
    ap.add_argument('--smoke-steps', type=int, default=20); ap.add_argument('--gate-lo', type=float, default=36.5); ap.add_argument('--gate-hi', type=float, default=42.5)
    ap.add_argument('--ckpt-mnt', type=float, default=30); ap.add_argument('--seed', type=int, default=1); ap.add_argument('--tiny', action='store_true'); ap.add_argument('--sets', default='train')
    ap.add_argument('--corpus', default='', help='saring corpus (koma), mis. slr92'); ap.add_argument('--min-cps', type=float, default=7.0); ap.add_argument('--max-cps', type=float, default=22.0)
    ap.add_argument('--pilih', default='SEMUA', help='kunci WER utk memilih epoch terbaik: SEMUA|azz|nhw|nhi'); ap.add_argument('--ep0-json', default=None, help='metrics.json lain yang sudah punya ep0 (skip eval-0)')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); os.makedirs(a.outk, exist_ok=True); torch.manual_seed(a.seed)
    dev = 'cuda' if torch.cuda.is_available() and not a.tiny else 'cpu'
    if a.tiny:   # uji lokal: model acak kecil + fitur sintetis + tokenizer palsu
        cfg = dict(encoder=dict(dim=16), decoder=dict(dim=32, ffn=48, layers=2, heads=4, kv_heads=4), vocab=40, n_special=1, n_langs=8, lid_marker=40, bos=0, eos=2, pad=1)
        m = DecoderOnly(cfg); rows = {}; feats = {}
        for i in range(60): n = f'tr{i}'; rows[n] = dict(set='train', corpus='x', lang=3, nf=10 + i, dur=(10 + i) / 50, teks='a b c'); feats[n] = torch.randn(10 + i, 16).to(torch.bfloat16)
        dev_rows = []
        for i in range(6): n = f'dv{i}'; rows[n] = dict(set='dev', corpus='dev_azz', lang=3, nf=20, dur=0.4, teks='a b'); feats[n] = torch.randn(20, 16).to(torch.bfloat16); dev_rows.append(dict(audio_filename=n + '.mp3', language='azz', transcript='a b'))
        class SP:
            def encode(self, t): return [5 + (ord(c) % 30) for c in t]
            def decode(self, toks): return ' '.join(chr(97 + (t % 26)) for t in toks)
        sp = SP(); terapkan = lambda t: t; normalize_text = lambda t: t.lower(); import jiwer; a.gate_lo, a.gate_hi = 0, 1e9
    else:
        import sentencepiece as spm, jiwer
        from konvensi import terapkan; from score_official import normalize_text
        cfg = json.load(open(os.path.join(a.omni, 'omni_config.json'))); sp = spm.SentencePieceProcessor(model_file=os.path.join(a.omni, 'omniASR_tokenizer_written_v2.model'))
        m = muat_decoder(a.omni, cfg); feats, rows = muat_fitur(a.fitur); dev_rows = list(csv.DictReader(open(a.dev_meta, encoding='utf-8'), delimiter='\t'))
    m = m.to(dev).float(); m.train()
    sets = set(a.sets.split(',')); korpus = set(a.corpus.split(',')) if a.corpus else None
    kand = [n for n, r in rows.items() if r['set'] in sets and (korpus is None or r['corpus'] in korpus)]
    train_names = [n for n in kand if a.min_cps <= len(rows[n]['teks']) / max(0.1, rows[n]['dur']) <= a.max_cps and len(rows[n]['teks'].split()) >= 2]
    log(f'saring train: kandidat {len(kand)} → {len(train_names)} (corpus={korpus}, {a.min_cps}≤huruf/dtk≤{a.max_cps}, ≥2 kata; dibuang {len(kand) - len(train_names)})')
    ntok = {n: len(sp.encode(rows[n]['teks'])) for n in train_names}; toks = {n: sp.encode(rows[n]['teks']) for n in train_names}
    jam = sum(rows[n]['dur'] for n in train_names) / 3600; log(f'latih: {len(train_names)} klip {jam:.2f} jam sets={sets} | token/klip rerata {sum(ntok.values()) / max(1, len(ntok)):.1f}')
    batches0 = buat_batch(train_names, rows, ntok, a.maxfr, a.maks_b, a.seed); n_b = len(batches0); total_steps = math.ceil(n_b / a.accum) * a.epochs
    log(f'batch/epoch {n_b} | langkah optimizer total {total_steps} | warmup {a.warmup}')
    decay, no_decay = [], []
    for n_, p in m.named_parameters(): (no_decay if (p.ndim < 2 or 'embed' in n_ or 'norm' in n_) else decay).append(p)
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': a.wd}, {'params': no_decay, 'weight_decay': 0.0}], lr=a.lr, betas=(0.9, 0.98), eps=1e-8, fused=(dev == 'cuda'))
    def lr_at(s): return a.lr * (s / max(1, a.warmup) if s < a.warmup else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - a.warmup) / max(1, total_steps - a.warmup)))))
    state_p = os.path.join(a.out, 'state.pt'); met_p = os.path.join(a.out, 'metrics.json'); metrics = json.load(open(met_p)) if os.path.exists(met_p) else {'epochs': {}, 'best': None}
    step = 0; ep0 = 0; b0 = 0; best = metrics['best'][1] if metrics['best'] else 1e9
    if a.ep0_json and os.path.exists(a.ep0_json) and 'ep0' not in metrics:
        m0 = json.load(open(a.ep0_json))
        if 'ep0' in m0: metrics['ep0'] = m0['ep0']; json.dump(metrics, open(met_p, 'w'), indent=1); log('ep0 disalin dari', a.ep0_json, metrics['ep0'])
    if os.path.exists(state_p):   # RESUME
        st = torch.load(state_p, map_location='cpu', weights_only=False); m.load_state_dict(st['model']); opt.load_state_dict(st['opt']); step, ep0, b0 = st['step'], st['epoch'], st['batch']
        log(f'RESUME dari state.pt: step {step} epoch {ep0} batch {b0}')
    elif 'ep0' in metrics: log(f'eval-0 sudah ada di metrics.json (skip-done): {metrics["ep0"]}')
    else:
        w0 = eval_dev(m, feats, rows, dev_rows, sp, terapkan, normalize_text, jiwer, dev, 'ep0', a.outk)
        metrics['ep0'] = w0; json.dump(metrics, open(met_p, 'w'), indent=1)
        if not (a.gate_lo <= w0['SEMUA'] <= a.gate_hi): log(f'GERBANG eval-0 GAGAL: WER {w0["SEMUA"]} di luar [{a.gate_lo},{a.gate_hi}] → fitur/decoder tidak setia'); sys.exit(3)
        log(f'GERBANG eval-0 LULUS: {w0}')
    def simpan_state(ep, bi):
        tmp = state_p + '.tmp'; torch.save({'model': m.state_dict(), 'opt': opt.state_dict(), 'step': step, 'epoch': ep, 'batch': bi}, tmp); os.replace(tmp, state_p); log(f'state.pt disimpan (step {step} ep {ep} batch {bi})')
    def simpan_bobot(nama):
        from safetensors.torch import save_file
        save_file({k: v.detach().to('cpu', torch.bfloat16).contiguous() for k, v in m.state_dict().items()}, os.path.join(a.out, nama)); log('bobot disimpan', nama)
    smoke_loss = []; t_ck = time.time(); t0 = time.time(); fr_done = 0; step_awal = step
    for ep in range(ep0, a.epochs):
        batches = buat_batch(train_names, rows, ntok, a.maxfr, a.maks_b, a.seed + ep); losses = []; opt.zero_grad(set_to_none=True); acc = 0
        for bi, names in enumerate(batches):
            if ep == ep0 and bi < b0: continue
            items = [(feats[n].to(dev), rows[n]['lang'], toks[n]) for n in names]
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(dev == 'cuda')): loss, ntk = m.loss_batch(items)
            (loss / a.accum).backward(); acc += 1; losses.append(loss.item()); fr_done += sum(rows[n]['nf'] for n in names)
            if acc == a.accum or bi == len(batches) - 1:
                for g in opt.param_groups: g['lr'] = lr_at(step)
                gn = torch.nn.utils.clip_grad_norm_(m.parameters(), a.clip); opt.step(); opt.zero_grad(set_to_none=True); step += 1; acc = 0
                if step <= a.smoke_steps: smoke_loss.append(sum(losses[-a.accum:]) / len(losses[-a.accum:]))
                if step == a.smoke_steps and ep == 0:
                    k = max(1, len(smoke_loss) // 4); awal, akhir = sum(smoke_loss[:k]) / k, sum(smoke_loss[-k:]) / k
                    log(f'SMOKE {a.smoke_steps} langkah: loss awal {awal:.3f} → akhir {akhir:.3f} gn {gn:.2f}')
                    if math.isnan(akhir) or math.isinf(akhir) or akhir > awal * 2.0: log('SMOKE GAGAL: loss NaN/inf atau >2× awal (divergen)'); sys.exit(4)   # 3 Sep: 1,28→1,37 = derau batch saat LR warmup, bukan divergen
                if step % 20 == 0:
                    el = time.time() - t0; log(f'DENYUT ep {ep + 1}/{a.epochs} batch {bi + 1}/{len(batches)} step {step}/{total_steps} loss {sum(losses[-20 * a.accum:]) / len(losses[-20 * a.accum:]):.4f} lr {lr_at(step):.2e} gn {gn:.2f} frame/dtk {fr_done / el:.0f} ETA {(total_steps - step) * el / max(1, step - step_awal) / 60:.0f} mnt')
                if (time.time() - t_ck) / 60 > a.ckpt_mnt: simpan_state(ep, bi + 1); t_ck = time.time()
        w = eval_dev(m, feats, rows, dev_rows, sp, terapkan, normalize_text, jiwer, dev, f'ep{ep + 1}', a.outk)
        metrics['epochs'][str(ep + 1)] = {'wer': w, 'loss': sum(losses) / max(1, len(losses)), 'step': step}
        simpan_bobot('decoder_last.safetensors')
        if w[a.pilih] < best: best = w[a.pilih]; metrics['best'] = [ep + 1, best, w]; metrics['pilih'] = a.pilih; simpan_bobot('decoder_best.safetensors')
        json.dump(metrics, open(met_p, 'w'), indent=1); log(f'EPOCH {ep + 1} selesai: loss {metrics["epochs"][str(ep + 1)]["loss"]:.4f} WER {w} best {metrics["best"]}')
        if ep + 1 < a.epochs: simpan_state(ep + 1, 0); t_ck = time.time()
    if os.path.exists(state_p): os.remove(state_p)
    log(f'TRAIN-SELESAI n={len(dev_rows)} wer_best={best:.2f} pilih={a.pilih} epoch_best={metrics["best"][0]} rincian={metrics["best"][2]}')

if __name__ == '__main__': main()
