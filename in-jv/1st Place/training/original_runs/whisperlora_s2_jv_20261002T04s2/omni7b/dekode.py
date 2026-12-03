"""Dekoder bersama (dipakai rute.DecSet di main.py DAN latih_decoder.DecoderOnly saat eval — supaya ukuran fold = kemasan):
- greedy(model, pre, max_new) → (toks, skor)   skor = jumlah log-prob token (termasuk eos)
- beam(model, pre, max_new, beam, alpha) → (toks, skor)   beam search dgn KV-cache (DynamicCache.reorder_cache), skor ternormalisasi panjang (alpha)
model butuh: .cfg (eos), .decoder (LlamaModel), .text_embed, .final_proj. pre: [1, S+3, D] fp32/bf16 (prefix audio+lid+lang+bos)."""
import torch, torch.nn.functional as F

@torch.inference_mode()
def greedy(model, pre, max_new):
    c = model.cfg; dev = pre.device
    out = model.decoder(inputs_embeds=pre, use_cache=True); past = out.past_key_values; logits = model.final_proj(out.last_hidden_state[:, -1]).float(); toks = []; skor = 0.0
    for _ in range(max_new):
        lp = F.log_softmax(logits, -1)[0]; t = int(lp.argmax()); skor += float(lp[t])
        if t == c['eos']: break
        toks.append(t); out = model.decoder(inputs_embeds=model.text_embed(torch.tensor([[t]], device=dev)).to(pre.dtype), past_key_values=past, use_cache=True); past = out.past_key_values
        logits = model.final_proj(out.last_hidden_state[:, -1]).float()
    return toks, skor

@torch.inference_mode()
def beam(model, pre, max_new, beam=4, alpha=0.6):
    """beam search sederhana: hipotesis (toks, logp, selesai); tiap langkah top-k gabungan; selesai bila k hipotesis tuntas & tak ada yg aktif bisa melampaui.
    Skor akhir = logp / ((5+len)/6)^alpha (GNMT). Mengembalikan hipotesis terbaik (toks tanpa eos, skor ternormalisasi)."""
    c = model.cfg; dev = pre.device; eos = c['eos']
    out = model.decoder(inputs_embeds=pre, use_cache=True); past = out.past_key_values
    logp = F.log_softmax(model.final_proj(out.last_hidden_state[:, -1]).float(), -1)[0]       # [V]
    k = min(beam, logp.numel()); top = torch.topk(logp, k); toks = top.indices.tolist(); lps = top.values.tolist()
    # perbanyak cache ke k beam
    past.reorder_cache(torch.zeros(k, dtype=torch.long, device=dev))
    hyps = [([t], lp, t == eos) for t, lp in zip(toks, lps)]   # (tokens termasuk eos bila selesai, logp, done)
    selesai = [h for h in hyps if h[2]]; aktif = [h for h in hyps if not h[2]]
    def norm(lp, n): return lp / (((5.0 + n) / 6.0) ** alpha)
    langkah = 1
    while aktif and langkah < max_new:
        # jalankan satu langkah utk semua hipotesis aktif (urutan = indeks beam mereka di cache)
        idx = torch.tensor([hyps.index(h) for h in aktif], device=dev)   # posisi beam di cache
        if idx.numel() != k or not torch.equal(idx, torch.arange(k, device=dev)): past.reorder_cache(idx)
        last = torch.tensor([[h[0][-1]] for h in aktif], device=dev)
        out = model.decoder(inputs_embeds=model.text_embed(last).to(pre.dtype), past_key_values=past, use_cache=True); past = out.past_key_values
        lp = F.log_softmax(model.final_proj(out.last_hidden_state[:, -1]).float(), -1)   # [B, V]
        kand = lp + torch.tensor([h[1] for h in aktif], device=dev)[:, None]
        kk = min(beam, kand.numel()); top = torch.topk(kand.view(-1), kk); baris = (top.indices // lp.shape[1]).tolist(); tok = (top.indices % lp.shape[1]).tolist(); val = top.values.tolist()
        baru = []; asal = []
        for b, t, v in zip(baris, tok, val):
            h = aktif[b]; nh = (h[0] + [t], v, t == eos)
            if nh[2]: selesai.append(nh)
            else: baru.append(nh); asal.append(b)
        # hentikan bila skor ternormalisasi terbaik yg selesai ≥ batas atas hipotesis aktif terbaik
        if selesai and baru:
            best_done = max(norm(h[1], len(h[0])) for h in selesai); best_act = max(norm(h[1], len(h[0]) + 1) for h in baru)
            if best_done >= best_act and len(selesai) >= beam: break
        if not baru: break
        past.reorder_cache(torch.tensor(asal, device=dev)); hyps = baru; aktif = baru; k = len(baru); langkah += 1
    if not selesai: selesai = aktif or hyps
    best = max(selesai, key=lambda h: norm(h[1], len(h[0])))
    toks = [t for t in best[0] if t != eos]
    return toks, norm(best[1], len(best[0]))

@torch.inference_mode()
def greedy_batch(model, pres, max_news):
    """5 Sep: greedy BATCH (left-pad + attention_mask; RoPE relatif → identik dgn greedy tunggal hingga presisi numerik).
    pres: daftar prefix [1,S_i,D]; max_news: batas token per baris. → daftar (toks, skor) sejajar dgn pres."""
    c = model.cfg; dev = pres[0].device; dt = pres[0].dtype; B = len(pres); L = max(p.shape[1] for p in pres); D = pres[0].shape[2]
    emb = torch.zeros(B, L, D, device=dev, dtype=dt); mask = torch.zeros(B, L, dtype=torch.long, device=dev)
    for i, p in enumerate(pres): emb[i, L - p.shape[1]:] = p[0]; mask[i, L - p.shape[1]:] = 1
    out = model.decoder(inputs_embeds=emb, attention_mask=mask, use_cache=True); past = out.past_key_values
    logits = model.final_proj(out.last_hidden_state[:, -1]).float()
    toks = [[] for _ in range(B)]; skor = [0.0] * B; done = [False] * B; eos = c['eos']
    for step in range(max(max_news)):
        lp = F.log_softmax(logits, -1); t = lp.argmax(-1)                     # [B]
        for i in range(B):
            if done[i]: continue
            if len(toks[i]) >= max_news[i]: done[i] = True; continue   # = greedy tunggal: berhenti setelah max_new token tanpa menambah skor
            ti = int(t[i]); skor[i] += float(lp[i, ti])
            if ti == eos: done[i] = True
            else: toks[i].append(ti)
        if all(done): break
        te = model.text_embed(t[:, None]).to(dt); mask = torch.cat([mask, torch.ones(B, 1, dtype=torch.long, device=dev)], 1)
        out = model.decoder(inputs_embeds=te, attention_mask=mask, past_key_values=past, use_cache=True); past = out.past_key_values
        logits = model.final_proj(out.last_hidden_state[:, -1]).float()
    return list(zip(toks, skor))

@torch.inference_mode()
def greedy_ens(models, pres, max_new):
    """5 Sep: ENSEMBLE greedy: beberapa model (decoder berbeda; prefix masing-masing, mis. dari encoder LoRA berbeda) berjalan sejajar,
    log-prob dirata-rata tiap langkah, token argmax sama dimasukkan ke semua. → (toks, skor)."""
    c = models[0].cfg; dev = pres[0].device; pasts = []; lps = []
    for mo, pre in zip(models, pres):
        out = mo.decoder(inputs_embeds=pre, use_cache=True); pasts.append(out.past_key_values); lps.append(F.log_softmax(mo.final_proj(out.last_hidden_state[:, -1]).float(), -1)[0])
    toks = []; skor = 0.0
    for _ in range(max_new):
        lp = torch.stack(lps).mean(0); t = int(lp.argmax()); skor += float(lp[t])
        if t == c['eos']: break
        toks.append(t); lps = []
        for i, mo in enumerate(models):
            out = mo.decoder(inputs_embeds=mo.text_embed(torch.tensor([[t]], device=dev)).to(pres[i].dtype), past_key_values=pasts[i], use_cache=True); pasts[i] = out.past_key_values
            lps.append(F.log_softmax(mo.final_proj(out.last_hidden_state[:, -1]).float(), -1)[0])
    return toks, skor

@torch.inference_mode()
def sample_batch(model, pres, max_news, n=8, eps=0.01, temp=1.0, seed=0):
    """14 Sep (paper Jinnai TMLR 2026, MBR utk ASR): epsilon-sampling BATCH — tiap prefix digandakan n kali; tiap langkah p=softmax(logit/temp),
    token dgn p<eps dibuang, dinormalkan ulang, lalu diundi. Skor = jumlah log-prob (temp 1) token terpilih. Per sampel independen (sah aturan).
    → daftar per prefix: list n × (toks, skor)."""
    c = model.cfg; dev = pres[0].device; dt = pres[0].dtype; B0 = len(pres); B = B0 * n; L = max(p.shape[1] for p in pres); D = pres[0].shape[2]
    g = torch.Generator(device=dev); g.manual_seed(seed)
    emb = torch.zeros(B, L, D, device=dev, dtype=dt); mask = torch.zeros(B, L, dtype=torch.long, device=dev); mxs = []
    for i, p in enumerate(pres):
        for j in range(n): emb[i * n + j, L - p.shape[1]:] = p[0]; mask[i * n + j, L - p.shape[1]:] = 1; mxs.append(max_news[i])
    out = model.decoder(inputs_embeds=emb, attention_mask=mask, use_cache=True); past = out.past_key_values
    logits = model.final_proj(out.last_hidden_state[:, -1]).float()
    toks = [[] for _ in range(B)]; skor = [0.0] * B; done = [False] * B; eos = c['eos']
    for step in range(max(mxs)):
        lp = F.log_softmax(logits, -1); p = torch.softmax(logits / temp, -1); p = torch.where(p < eps, torch.zeros_like(p), p)
        p = p / p.sum(-1, keepdim=True).clamp_min(1e-12); t = torch.multinomial(p, 1, generator=g)[:, 0]
        for i in range(B):
            if done[i]: continue
            if len(toks[i]) >= mxs[i]: done[i] = True; continue
            ti = int(t[i]); skor[i] += float(lp[i, ti])
            if ti == eos: done[i] = True
            else: toks[i].append(ti)
        if all(done): break
        te = model.text_embed(t[:, None]).to(dt); mask = torch.cat([mask, torch.ones(B, 1, dtype=torch.long, device=dev)], 1)
        out = model.decoder(inputs_embeds=te, attention_mask=mask, past_key_values=past, use_cache=True); past = out.past_key_values
        logits = model.final_proj(out.last_hidden_state[:, -1]).float()
    return [[(toks[i * n + j], skor[i * n + j]) for j in range(n)] for i in range(B0)]
