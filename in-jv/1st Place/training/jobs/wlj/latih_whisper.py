#!/usr/bin/env python3
"""[jv 2 Okt 2026, tuas WL] SALINAN track-spanglish/jobs/whisperft_es/latih_whisper.py (resep es v12, 27 Sep) — DUA perubahan saja, keduanya utk jv:
  (1) --bahasa (bawaan 'id'): token bahasa target = bahasa dekode paket jv (main_kolam3w WH_LANG='id', satu lintasan); es mengacak es/en krn paket es memakai 2 lintasan.
  (2) baris tanpa 'seg' boleh berstempel waktu satu segmen [0, durasi] (seg diisi job dari manifest; manifest jv tak punya stempel per ujaran).
  Resep lain PERSIS: LoRA r32 α64 dropout 0 · q/k/v/out+fc1/fc2 encoder lapis 8–31 + semua lapis decoder · lr 6e-5 cosine warmup 30 · bs 16×ga 2 · bf16 · FA2 · aug ringan.
LATIH WHISPER-FT (27 Sep) — Whisper large-v3 + LoRA di Bangor (non-VAL) [+ DS-3 sintetis], untuk MENGGANTI 2 anggota Whisper ZS (lv3 es/auto) di paket.
HIPOTESIS: Whisper ZS kita 29–39 WER sendirian tetap memberi ROVER −0,52 (keragaman keluarga). Whisper yang di-FT di Miami mencapai ±8,7 dev sendirian
  (repo publik pesaing raut7218/lit-spanglish-asr, CONTEXT.md, 24 Sep: lv3 LoRA 0,0859–0,0873). Anggota berkeluarga-beda yang KUAT ⇒ ROVER turun jelas.
  Risiko (catatan jv 17 Sep): FT membuat Whisper berkorelasi dgn Qwen ⇒ nilai anggota turun. Diputuskan di harness/ganti_whisperft.py (gerbang pra-daftar).
Resep SENDIRI (27 Sep, perintah user "jangan ambil mentah, modifikasi agar tdk mirip"; pesaing hanya bukti bahwa Whisper-FT kuat — kode & resepnya TIDAK
  dipakai): LoRA r32 α64 (rasio α/r 2 = pola experts Omni kita) dropout 0 pada q/k/v/out_proj + fc1/fc2 encoder lapis 8–31 (adaptasi akustik lebih dalam utk
  audio ponsel/WhatsApp) & SEMUA lapis decoder; lr 6e-5 cosine, warmup 30, batch efektif 32, 450 langkah, bf16, FA2 (aturan user). Semua bisa diatur argumen.
  (run 0100wf memakai varian awal r64/α64/enc16/lr1e-4/bs48/300 langkah = pembanding.)
Target: <|sot|><|lang|><|transcribe|> lalu (a) <|notimestamps|> teks, atau (b) BERSTEMPEL WAKTU per ujaran (<|t0|> teks <|t1|> …) utk 50 % jendela
  Bangor (seg tersedia) — paket memakai faster-whisper mode stempel waktu (bawaan) utk audio > 30 dtk; FT tanpa stempel bisa merusak pencarian jendela.
  Bahasa: es/en acak 50/50 per contoh (benih tetap) ⇒ lintasan paket lang='es' DAN lang=None (deteksi) sama-sama ter-FT.
Augmentasi ringan: derau gaussian SNR 10–30 dB (p 0,4), gain ±6 dB (p 0,5), tempo 0,9–1,1 via resample (p 0,3; stempel diskalakan).
Simpan adapter tiap --simpan langkah (RESUME: lanjut dari adapter+optimizer terakhir). DENYUT tiap 10 langkah. Tanpa fallback senyap.
Pakai: latih_whisper.py --model DIR --data a.jsonl[,b.jsonl] --out DIR [--langkah 300] [--simpan 150] [--smoke]"""
import argparse, json, math, os, random, sys, time
import numpy as np, soundfile as sf, torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from peft import LoraConfig, get_peft_model, PeftModel
ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True); ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--langkah', type=int, default=450); ap.add_argument('--simpan', type=int, default=150); ap.add_argument('--lr', type=float, default=6e-5)
ap.add_argument('--bs', type=int, default=16); ap.add_argument('--ga', type=int, default=2); ap.add_argument('--warmup', type=int, default=30)
ap.add_argument('--r', type=int, default=32); ap.add_argument('--alpha', type=int, default=64); ap.add_argument('--enc_dari', type=int, default=8)
ap.add_argument('--init_adapter', default='', help='TAHAP-2: mulai dari adapter LoRA ini (optimizer baru); kosong = LoRA baru')
ap.add_argument('--p_ts', type=float, default=0.5); ap.add_argument('--bahasa', default='id'); ap.add_argument('--tag-per-baris', action='store_true', help='2 Okt WT: token bahasa = tag baris (Javanese→jw, Indonesian→id); baris tanpa tag (dev) → acak dari --bahasa'); ap.add_argument('--seed', type=int, default=20260927); ap.add_argument('--smoke', action='store_true')
a = ap.parse_args()
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
t0 = time.time(); log = lambda *x: print(f'[{time.time()-t0:7.0f}s]', *x, flush=True)
rows = [r for p in a.data.split(',') for r in map(json.loads, open(p, encoding='utf-8')) if r.get('duration', 0) <= 29.9 and r.get('ref', '').strip()]
assert len(rows) >= (2 if a.smoke else 200 if a.init_adapter else 1000), f'data latih kurang: {len(rows)}'   # tahap-2: data kecil (dev ×3 + Bangor), 0630t2 FAIL krn gerbang 1000
log(f'data latih {len(rows)} baris · berstempel-mungkin {sum(1 for r in rows if r.get("seg"))} · jam {sum(r["duration"] for r in rows)/3600:.1f}')
proc = WhisperProcessor.from_pretrained(a.model); tok = proc.tokenizer; fe = proc.feature_extractor
model = WhisperForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation='flash_attention_2').cuda()
assert model.config._attn_implementation == 'flash_attention_2', model.config._attn_implementation
SOT = tok.convert_tokens_to_ids('<|startoftranscript|>'); TR = tok.convert_tokens_to_ids('<|transcribe|>'); NOTS = tok.convert_tokens_to_ids('<|notimestamps|>')
EOT = tok.convert_tokens_to_ids('<|endoftext|>'); BHS = a.bahasa.split(','); LANG = {l: tok.convert_tokens_to_ids(f'<|{l}|>') for l in BHS}
TS0 = tok.convert_tokens_to_ids('<|0.00|>'); TS1 = tok.convert_tokens_to_ids('<|0.02|>')
assert TS1 == TS0 + 1 and tok.convert_tokens_to_ids('<|30.00|>') == TS0 + 1500, 'token stempel waktu tak berurutan'
assert len({SOT, TR, NOTS, EOT, TS0, *LANG.values()}) == 5 + len(BHS) and tok.unk_token_id not in (SOT, TR, NOTS, TS0, *LANG.values()), 'token khusus Whisper tak ditemukan'
teks_id = lambda s: tok(' ' + ' '.join(s.split()), add_special_tokens=False).input_ids
TAGMAP = {'Javanese': 'jw', 'Indonesian': 'id'}
if a.tag_per_baris: assert set(TAGMAP.values()) <= set(BHS), f'--bahasa harus memuat id,jw: {BHS}'; log(f'tag per baris: ' + str({k: sum(1 for r in rows if r.get('tag') == k) for k in TAGMAP}) + f' · tanpa tag {sum(1 for r in rows if r.get("tag") not in TAGMAP)} (acak)')
ts = lambda t: TS0 + int(round(min(30.0, max(0.0, t)) / 0.02))
def target(r, tempo):
    lang = (TAGMAP.get(r.get('tag')) if a.tag_per_baris else None) or random.choice(BHS); pre = [SOT, LANG[lang], TR]
    if r.get('seg') and random.random() < a.p_ts:
        ids = []
        for t_a, t_b, s in r['seg']:
            ids += [ts(t_a / tempo)] + teks_id(s) + [ts(t_b / tempo)]
        return pre + ids + [EOT]
    return pre + [NOTS] + teks_id(r['ref']) + [EOT]
def audio(r):
    y, sr = sf.read(r['audio'], dtype='float32'); y = y.mean(1) if y.ndim > 1 else y; assert sr == 16000, (r['audio'], sr)
    tempo = 1.0
    tt = random.uniform(0.9, 1.1)
    if random.random() < 0.3 and len(y) / tt <= 29.9 * 16000:   # tempo hanya bila hasilnya tetap ≤29,9 dtk (tak ada teks target di audio terpotong)
        tempo = tt; n = int(len(y) / tempo); y = np.interp(np.linspace(0, len(y) - 1, n), np.arange(len(y)), y).astype(np.float32)
    if random.random() < 0.5: y = y * 10 ** (random.uniform(-6, 6) / 20)
    if random.random() < 0.4:
        p = float(np.mean(y ** 2)) + 1e-10; y = y + np.random.randn(len(y)).astype(np.float32) * math.sqrt(p / 10 ** (random.uniform(10, 30) / 10))
    return y[:int(29.9 * 16000)], tempo
def batch(rs):
    ys, lab = [], []
    for r in rs:
        y, tempo = audio(r); ys.append(y); lab.append(target(r, tempo))
    feat = fe(ys, sampling_rate=16000, return_tensors='pt').input_features.to('cuda', torch.bfloat16)
    L = max(len(x) for x in lab); assert L <= 448, f'target {L} token > 448'
    dec = torch.full((len(lab), L - 1), EOT, dtype=torch.long); lb = torch.full((len(lab), L - 1), -100, dtype=torch.long)
    for k, x in enumerate(lab):
        dec[k, :len(x) - 1] = torch.tensor(x[:-1]); lb[k, :len(x) - 1] = torch.tensor(x[1:])
    lb[:, :2] = -100   # token bahasa & tugas = prompt paksa (bukan tebakan), sama spt dekode lang dipaksa; <|notimestamps|>/stempel pertama TETAP dipelajari
    return feat, dec.cuda(), lb.cuda()
target_mod = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n.rsplit('.', 1)[-1] in ('q_proj', 'k_proj', 'v_proj', 'out_proj', 'fc1', 'fc2')
              and ((n.startswith('model.encoder.layers.') and int(n.split('.')[3]) >= a.enc_dari) or n.startswith('model.decoder.layers.'))]
assert len(target_mod) == (32 - a.enc_dari) * 6 + 32 * 10, f'modul LoRA {len(target_mod)} ≠ {(32 - a.enc_dari) * 6 + 320}'   # enc: q,k,v,out,fc1,fc2 · dec: self q,k,v,out + cross q,k,v,out + fc1,fc2
os.makedirs(a.out, exist_ok=True); ck = [d for d in os.listdir(a.out) if d.startswith('langkah_') and os.path.exists(os.path.join(a.out, d, 'optim.pt'))]
mulai = 0
if ck:
    last = max(ck, key=lambda d: int(d.split('_')[1])); mulai = int(last.split('_')[1])
    model = PeftModel.from_pretrained(model, os.path.join(a.out, last), is_trainable=True); log(f'RESUME dari {last}')
elif a.init_adapter:
    model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True); log(f'TAHAP-2 dari adapter {a.init_adapter}')
else:
    model = get_peft_model(model, LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=0.0, target_modules=target_mod, bias='none'))
ntr = sum(p.numel() for p in model.parameters() if p.requires_grad); log(f'param latih {ntr/1e6:.1f} M · modul LoRA {len(target_mod)}')
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / a.warmup if s < a.warmup else 0.5 * (1 + math.cos(math.pi * (s - a.warmup) / max(1, a.langkah - a.warmup))))
if ck:
    st = torch.load(os.path.join(a.out, last, 'optim.pt'), map_location='cuda', weights_only=False); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched'])
    random.setstate(st['py']); np.random.set_state(st['np'])
model.train(); urut = []; nan = 0; rl = []; lompat = 0
for step in range(mulai, a.langkah):
    opt.zero_grad(set_to_none=True); tot = 0.0
    for _ in range(a.ga):
        if len(urut) < a.bs: urut += random.sample(range(len(rows)), len(rows))
        rs = [rows[urut.pop()] for _ in range(a.bs)]
        feat, dec, lb = batch(rs)
        out = model(input_features=feat, decoder_input_ids=dec, labels=lb)
        loss = out.loss / a.ga
        if not torch.isfinite(loss): nan += 1; continue
        loss.backward(); tot += float(loss)
    if nan > max(3, 0.02 * (step + 1) * a.ga): raise SystemExit(f'NaN terlalu sering: {nan}')
    # 2 Okt 14:3x (FAIL 14wt3 langkah ±231: loss finit tapi gradien non-finit → clip inf×0 = NaN → SEMUA bobot NaN → semua batch NaN):
    # norma gradien non-finit → langkah DILEWATI (bobot & optimizer utuh); terlalu sering → gagal nyaring. Langkah normal tak berubah.
    gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    if torch.isfinite(gn): opt.step()
    else:
        lompat += 1; log(f'LOMPAT langkah {step+1}: norma gradien {float(gn)} (total lompat {lompat})')
        if lompat > max(3, 0.01 * (step + 1 - mulai)): raise SystemExit(f'langkah dilewati terlalu sering: {lompat}')
    sched.step(); rl.append(tot)
    if step == mulai: log(f'loss langkah pertama {tot:.3f}'); assert tot < 6, f'loss awal {tot:.2f} terlalu tinggi (label/kolator salah?)'
    if (step + 1) % 10 == 0: log(f'DENYUT langkah {step+1}/{a.langkah} loss {np.mean(rl[-10:]):.3f} lr {sched.get_last_lr()[0]:.2e} nan {nan}')
    if (step + 1) % a.simpan == 0 or step + 1 == a.langkah:
        d = os.path.join(a.out, f'langkah_{step+1}'); model.save_pretrained(d)
        torch.save({'opt': opt.state_dict(), 'sched': sched.state_dict(), 'py': random.getstate(), 'np': np.random.get_state()}, os.path.join(d, 'optim.pt'))
        log(f'SIMPAN {d}')
log(f'SELESAI langkah {a.langkah} · loss akhir {np.mean(rl[-10:]) if rl else float("nan"):.3f} · nan {nan} · lompat {lompat}')
