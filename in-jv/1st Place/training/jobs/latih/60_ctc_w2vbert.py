#!/usr/bin/env python3
"""60_ctc_w2vbert.py — fine-tune CTC encoder self-supervised (facebook/w2v-bert-2.0, MIT, 600M) pada manifest v2 (skema 11 kolom: id, sumber, audio,
ref, duration[ms]…) + eval dev greedy dan (opsional) + KenLM lewat pyctcdecode. Resume otomatis dari checkpoint HF Trainer terakhir yang utuh.
Tanpa fallback: gagal = exit≠0. DENYUT tiap log_steps (stdout). Label = normalize_text(ref) resmi (huruf besar dipertahankan; penilai peka kapital).
Pakai: 60_ctc_w2vbert.py train --model facebook/w2v-bert-2.0 --train m.jsonl --dev dev.jsonl --out $LIT_DATA/train/w1 [--epochs 5 --lr 5e-5 --bs 4 --grad_acc 8]
       60_ctc_w2vbert.py eval  --ckpt $LIT_DATA/train/w1/final --dev dev.jsonl --out $LIT_DATA/out_w1 [--lm $LIT_DATA/lm/jv.bin --alphas 0.3,0.5,0.8]
DOKCEK (10 Sep 2026): transformers 4.57 Wav2Vec2BertForCTC/Wav2Vec2BertProcessor(SeamlessM4TFeatureExtractor + Wav2Vec2CTCTokenizer); processor(audio,
 sampling_rate=16000) → input_features (fbank 80×2); blog HF "fine-tune w2v-bert-2.0 Mongolian": add_adapter=True, layerdrop 0, mask_time_prob 0,
 ctc_loss_reduction='mean', lr 5e-5, warmup 10 %. pyctcdecode.build_ctcdecoder(labels, kenlm_model_path, alpha, beta) dgn labels[pad]='' dan '|'→' '."""
import argparse, json, os, sys, time, glob, re
import numpy as np, torch, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib_teks import normalize_text
PAD, UNK, WB = '[PAD]', '[UNK]', '|'

def baca(p, limit=0):
    rows = [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
    return rows[:limit] if limit else rows

def teks_label(r): return normalize_text(r.get('ref') or '').replace(' ', WB)

def bangun_vocab(rows_list, path):
    if os.path.exists(path): return json.load(open(path, encoding='utf-8'))
    ch = set()
    for rows in rows_list:
        for r in rows: ch.update(teks_label(r))
    ch.discard(' '); v = {PAD: 0, UNK: 1}
    for c in sorted(ch): v[c] = len(v)
    os.makedirs(os.path.dirname(path), exist_ok=True); json.dump(v, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
    return v

def muat_processor(vocab_path, fe_src):
    from transformers import Wav2Vec2CTCTokenizer, SeamlessM4TFeatureExtractor, Wav2Vec2BertProcessor
    tok = Wav2Vec2CTCTokenizer(vocab_path, unk_token=UNK, pad_token=PAD, word_delimiter_token=WB)
    fe = SeamlessM4TFeatureExtractor.from_pretrained(fe_src)
    return Wav2Vec2BertProcessor(feature_extractor=fe, tokenizer=tok)

class DS(torch.utils.data.Dataset):
    def __init__(self, rows, proc, max_sec):
        # kapasitas CTC: keluaran model ±25 frame/dtk (fbank 50 fps -> adapter /2); target > kapasitas = loss inf.
        # saring target > 23*dtk (margin) — pelengkap ctc_zero_infinity (sabuk ganda).
        ok = []
        for r in rows:
            d = int(r['duration']) / 1000
            if 0.3 <= d <= max_sec and len(teks_label(r)) <= 23 * d: ok.append(r)
        self.rows = ok; self.proc = proc
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]; y, sr = sf.read(r['audio'], dtype='float32'); assert sr == 16000, r['audio']
        if y.ndim > 1: y = y.mean(axis=1)
        f = self.proc(y, sampling_rate=16000, return_tensors='np')['input_features'][0]
        lab = self.proc.tokenizer(teks_label(r)).input_ids
        return {'input_features': f, 'labels': lab}

class Collator:
    def __init__(self, proc): self.proc = proc
    def __call__(self, feats):
        b = self.proc.feature_extractor.pad([{'input_features': f['input_features']} for f in feats], padding=True, return_tensors='pt')
        L = self.proc.tokenizer.pad({'input_ids': [f['labels'] for f in feats]}, padding=True, return_tensors='pt')
        lab = L['input_ids'].masked_fill(L['attention_mask'].ne(1), -100); b['labels'] = lab
        return b

def ckpt_terakhir(out):
    cs = []
    for c in glob.glob(os.path.join(out, 'checkpoint-*')):
        if os.path.exists(os.path.join(c, 'trainer_state.json')) and glob.glob(os.path.join(c, '*.safetensors')): cs.append((int(c.rsplit('-', 1)[1]), c))
    return max(cs)[1] if cs else None

def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1): cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]

def logits_dev(model, proc, rows, bs, dev):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            b = rows[i:i + bs]; ys = []
            for r in b:
                y, sr = sf.read(r['audio'], dtype='float32'); assert sr == 16000
                ys.append(y.mean(axis=1) if y.ndim > 1 else y)
            inp = proc(ys, sampling_rate=16000, return_tensors='pt', padding=True).to(dev)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=(dev == 'cuda')):
                lg = model(**inp).logits.float()
            lens = inp['attention_mask'].sum(1) if 'attention_mask' in inp else None
            for k in range(len(b)):
                n = lg.shape[1]
                if lens is not None: n = model._get_feat_extract_output_lengths(lens[k]).item() if hasattr(model, '_get_feat_extract_output_lengths') else n
                out.append(torch.log_softmax(lg[k, :n], -1).cpu().numpy())
            if (i // bs) % 20 == 0: print(f'DENYUT eval {min(i + bs, len(rows))}/{len(rows)}', flush=True)
    return out

def wer_dari(hyps, rows):
    E = N = 0
    for h, r in zip(hyps, rows):
        R = normalize_text(r['ref'] or '').split(); H = normalize_text(h).split(); E += lev(H, R); N += len(R)
    return E / max(N, 1)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['train', 'eval'])
    ap.add_argument('--model', default='facebook/w2v-bert-2.0'); ap.add_argument('--ckpt'); ap.add_argument('--train'); ap.add_argument('--dev', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--epochs', type=float, default=5); ap.add_argument('--lr', type=float, default=5e-5)
    ap.add_argument('--bs', type=int, default=4); ap.add_argument('--grad_acc', type=int, default=8); ap.add_argument('--max_sec', type=float, default=30)
    ap.add_argument('--save_steps', type=int, default=200); ap.add_argument('--save_total_limit', type=int, default=2); ap.add_argument('--log_steps', type=int, default=25); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--max_steps', type=int, default=-1); ap.add_argument('--workers', type=int, default=6); ap.add_argument('--lm', default='')
    ap.add_argument('--alphas', default='0.3,0.5,0.8'); ap.add_argument('--beta', type=float, default=1.0); ap.add_argument('--eval_bs', type=int, default=8)
    ap.add_argument('--tiny_config', action='store_true', help='uji kering CPU: model acak kecil, bukan w2v-bert asli')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertConfig, Trainer, TrainingArguments
    devrows = baca(a.dev, a.limit)
    if a.mode == 'train':
        rows = baca(a.train, a.limit); vocab = bangun_vocab([rows, devrows], os.path.join(a.out, 'vocab.json'))
        proc = muat_processor(os.path.join(a.out, 'vocab.json'), a.model if not a.tiny_config else 'facebook/w2v-bert-2.0'); proc.save_pretrained(a.out)
        kw = dict(vocab_size=len(vocab), pad_token_id=vocab[PAD], ctc_loss_reduction='mean', ctc_zero_infinity=True, attention_dropout=0.0, hidden_dropout=0.0,
                  feat_proj_dropout=0.0, mask_time_prob=0.0, layerdrop=0.0, add_adapter=True)
        if a.tiny_config:
            cfg = Wav2Vec2BertConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128, output_hidden_size=64, adapter_kernel_size=3,
                                     num_adapter_layers=1, **kw); model = Wav2Vec2BertForCTC(cfg)
        else: model = Wav2Vec2BertForCTC.from_pretrained(a.model, **kw)
        ds = DS(rows, proc, a.max_sec); print(f'latih {len(ds)} baris (dari {len(rows)}; ≤{a.max_sec} dtk) · vocab {len(vocab)} · model {sum(p.numel() for p in model.parameters())/1e6:.0f}M', flush=True)
        targs = TrainingArguments(output_dir=a.out, per_device_train_batch_size=a.bs, gradient_accumulation_steps=a.grad_acc, learning_rate=a.lr, warmup_ratio=0.1,
                                  num_train_epochs=a.epochs, max_steps=a.max_steps, lr_scheduler_type='linear', bf16=(dev == 'cuda'), logging_steps=a.log_steps,
                                  save_steps=a.save_steps, save_total_limit=a.save_total_limit, dataloader_num_workers=a.workers, report_to=[], disable_tqdm=True,
                                  remove_unused_columns=False, gradient_checkpointing=(dev == 'cuda'), seed=20260827)
        tr = Trainer(model=model, args=targs, train_dataset=ds, data_collator=Collator(proc))
        last = ckpt_terakhir(a.out); print(f'RESUME dari {last}' if last else 'mulai dari awal', flush=True)
        tr.train(resume_from_checkpoint=last)
        fin = os.path.join(a.out, 'final'); tr.save_model(fin); proc.save_pretrained(fin); open(os.path.join(fin, '.complete'), 'w').write('ok')
        json.dump({'steps': tr.state.global_step, 'log': tr.state.log_history[-8:]}, open(os.path.join(a.out, 'train_info.json'), 'w'), indent=1)
        print(f'SELESAI latih langkah={tr.state.global_step}', flush=True); a.ckpt = fin
    # eval
    from transformers import Wav2Vec2BertProcessor
    proc = Wav2Vec2BertProcessor.from_pretrained(a.ckpt); model = Wav2Vec2BertForCTC.from_pretrained(a.ckpt).to(dev)
    t0 = time.time(); lg = logits_dev(model, proc, devrows, a.eval_bs, dev); print(f'logits dev {len(lg)} klip {time.time()-t0:.0f} dtk', flush=True)
    hyp_g = [proc.tokenizer.decode(np.argmax(l, -1), skip_special_tokens=True) for l in lg]   # greedy + collapse CTC
    hasil = {'greedy': wer_dari(hyp_g, devrows)}; print(f"WER greedy = {hasil['greedy']:.4f}", flush=True)
    with open(os.path.join(a.out, 'hyp_greedy.tsv'), 'w', encoding='utf-8') as f:
        for r, h in zip(devrows, hyp_g): f.write(f"{r['id']}\t{h}\n")
    if a.lm:
        from pyctcdecode import build_ctcdecoder
        # get_vocab() ikut menambah token spesial (<s>/</s>) di luar head model -> batasi ke lebar logits
        nlog = lg[0].shape[-1]; v = {t: i for t, i in proc.tokenizer.get_vocab().items() if i < nlog}; labels = [''] * nlog
        # PAD=blank ''; UNK wajib unik ('\u2047', dibuang pasca-dekode) — dua '' = ValueError duplicate pyctcdecode
        for tkn, i in v.items(): labels[i] = ' ' if tkn == WB else ('' if tkn == PAD else ('\u2047' if tkn == UNK else tkn))
        for al in [float(x) for x in a.alphas.split(',')]:
            dec = build_ctcdecoder(labels, kenlm_model_path=a.lm, alpha=al, beta=a.beta)
            hyps = [' '.join(dec.decode(l, beam_width=64).replace('\u2047', ' ').split()) for l in lg]; w = wer_dari(hyps, devrows); hasil[f'lm_a{al}'] = w
            print(f'WER +LM alpha={al} beta={a.beta} = {w:.4f}', flush=True)
            with open(os.path.join(a.out, f'hyp_lm_a{al}.tsv'), 'w', encoding='utf-8') as f:
                for r, h in zip(devrows, hyps): f.write(f"{r['id']}\t{h}\n")
    json.dump({'ckpt': a.ckpt, 'dev': a.dev, 'n': len(devrows), 'hasil': hasil}, open(os.path.join(a.out, 'eval.json'), 'w'), indent=1)
    print('SELESAI eval', json.dumps(hasil), flush=True)

if __name__ == '__main__': main()
