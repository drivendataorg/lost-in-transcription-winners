"""W7b — FINE-TUNE WHISPER sbg SISTEM KEDUA BEDA-ARSITEKTUR (encoder-decoder, tokenizer & pra-latih beda dari Qwen).
11 Sep 2026. Bukti pendorong: pemilih JENUH di ±0,173 walau kolam kandidat oracle 0,1385 — semua sinyal yang ada
berkorelasi dgn Qwen atau lemah (Qwen seed lain = 0 manfaat; CTC W1/MMS = sedikit; MBR = 0). Yang belum ada: sistem
KUAT yang galatnya independen. Whisper dilatih pada data yang SAMA (fondasi-D) supaya apel-lawan-apel; keluarannya:
(1) kandidat baru utk kolam, (2) skor teacher-forcing sbg penilai independen, (3) calon anggota ROVER/pemilih di zip
(runtime resmi punya transformers + faster-whisper/ctranslate2).
Resep: HF Seq2SeqTrainer, label = normalize_text(ref) resmi (kapital dipertahankan), prefix <|id|><|transcribe|>
<|notimestamps|>, lr 1e-5, warmup 5 %, bf16, grad-ckpt, resume dari checkpoint terakhir yang utuh. Klip ≤30 dtk.
Eval akhir: greedy dev 372 → WER resmi → eval.json. Uji kering: --tiny_config (openai/whisper-tiny, CPU, beberapa langkah).
Tanpa fallback senyap: gagal = exit != 0."""
import argparse, glob, json, os, sys, time
import numpy as np, torch, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib_teks import normalize_text


def baca(p, limit=0):
    rows = [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
    return rows[:limit] if limit else rows


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1): cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


class DS(torch.utils.data.Dataset):
    def __init__(self, rows, proc, max_sec):
        self.rows = [r for r in rows if 0.3 <= int(r['duration']) / 1000 <= max_sec]; self.proc = proc
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]; y, sr = sf.read(r['audio'], dtype='float32'); assert sr == 16000, r['audio']
        if y.ndim > 1: y = y.mean(axis=1)
        f = self.proc.feature_extractor(y, sampling_rate=16000, return_tensors='np').input_features[0]
        lab = self.proc.tokenizer(normalize_text(r.get('ref') or '')).input_ids     # sudah memuat prefix + eot
        return {'input_features': f, 'labels': lab}


class Collator:
    def __init__(self, proc, dec_start):
        self.proc = proc; self.dec_start = dec_start
    def __call__(self, feats):
        b = self.proc.feature_extractor.pad([{'input_features': f['input_features']} for f in feats], return_tensors='pt')
        L = self.proc.tokenizer.pad({'input_ids': [f['labels'] for f in feats]}, return_tensors='pt')
        lab = L['input_ids'].masked_fill(L['attention_mask'].ne(1), -100)
        if (lab[:, 0] == self.dec_start).all().item(): lab = lab[:, 1:]        # pola blog HF: buang token start (ditambah model)
        b['labels'] = lab
        return b


def ckpt_terakhir(out):
    cs = []
    for c in glob.glob(os.path.join(out, 'checkpoint-*')):
        if os.path.exists(os.path.join(c, 'trainer_state.json')) and glob.glob(os.path.join(c, '*.safetensors')): cs.append((int(c.rsplit('-', 1)[1]), c))
    return max(cs)[1] if cs else None


def wer_dev(model, proc, rows, dev, bs, lang, maxnew):
    model.eval(); hyps = []
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            b = rows[i:i + bs]; ys = []
            for r in b:
                y, sr = sf.read(r['audio'], dtype='float32'); assert sr == 16000
                y = y.mean(axis=1) if y.ndim > 1 else y; ys.append(y[:30 * 16000])
            feat = proc(ys, sampling_rate=16000, return_tensors='pt').input_features.to(dev).to(model.dtype)
            g = model.generate(feat, language=lang, task='transcribe', num_beams=1, max_new_tokens=maxnew)
            hyps += [t.strip() for t in proc.batch_decode(g, skip_special_tokens=True)]
            if (i // bs) % 20 == 0: print(f'DENYUT eval {min(i + bs, len(rows))}/{len(rows)}', flush=True)
    E = N = 0
    for h, r in zip(hyps, rows):
        R = normalize_text(r.get('ref') or '').split(); H = normalize_text(h).split(); E += lev(H, R); N += len(R)
    return E / max(N, 1), hyps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='openai/whisper-large-v3-turbo'); ap.add_argument('--train'); ap.add_argument('--dev', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--lang', default='id')
    ap.add_argument('--epochs', type=float, default=3); ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--bs', type=int, default=8); ap.add_argument('--grad_acc', type=int, default=2); ap.add_argument('--max_sec', type=float, default=30)
    ap.add_argument('--save_steps', type=int, default=300); ap.add_argument('--save_total_limit', type=int, default=1)
    ap.add_argument('--log_steps', type=int, default=25); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--max_steps', type=int, default=-1)
    ap.add_argument('--workers', type=int, default=6); ap.add_argument('--eval_bs', type=int, default=8); ap.add_argument('--maxnew', type=int, default=440)
    ap.add_argument('--tiny_config', action='store_true', help='uji kering CPU: openai/whisper-tiny')
    ap.add_argument('--grad_ckpt', default='auto', choices=['auto', 'on', 'off'], help="'on' memaksa grad-ckpt juga di CPU agar dry-run menguji jalur produksi")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    from transformers import WhisperForConditionalGeneration, WhisperProcessor, Seq2SeqTrainer, Seq2SeqTrainingArguments
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    nama = 'openai/whisper-tiny' if a.tiny_config else a.model
    proc = WhisperProcessor.from_pretrained(nama, language=a.lang, task='transcribe')
    proc.tokenizer.set_prefix_tokens(language=a.lang, task='transcribe')
    model = WhisperForConditionalGeneration.from_pretrained(nama)
    model.generation_config.language = a.lang; model.generation_config.task = 'transcribe'; model.generation_config.forced_decoder_ids = None
    model.config.forced_decoder_ids = None; model.config.suppress_tokens = []
    # grad-ckpt Whisper WAJIB use_cache=False; bila tidak: "Trying to backward through the graph a second time"
    # (insiden 16:02 — dry-run CPU lamaku tak menguji ini karena grad-ckpt hanya aktif di cuda). use_reentrant=False = jalur baru torch.
    GC = (dev == 'cuda') if a.grad_ckpt == 'auto' else (a.grad_ckpt == 'on')
    if GC: model.config.use_cache = False
    devrows = baca(a.dev, a.limit)
    if a.train:
        rows = baca(a.train, a.limit); ds = DS(rows, proc, a.max_sec)
        print(f'latih {len(ds)} baris (dari {len(rows)}; ≤{a.max_sec} dtk) · model {nama} {sum(p.numel() for p in model.parameters())/1e6:.0f}M', flush=True)
        targs = Seq2SeqTrainingArguments(output_dir=a.out, per_device_train_batch_size=a.bs, gradient_accumulation_steps=a.grad_acc,
                                         learning_rate=a.lr, warmup_ratio=0.05, num_train_epochs=a.epochs, max_steps=a.max_steps,
                                         lr_scheduler_type='linear', bf16=(dev == 'cuda'), logging_steps=a.log_steps, save_steps=a.save_steps,
                                         save_total_limit=a.save_total_limit, dataloader_num_workers=a.workers, report_to=[], disable_tqdm=True,
                                         remove_unused_columns=False, gradient_checkpointing=GC,
                                         gradient_checkpointing_kwargs={'use_reentrant': False} if GC else None,
                                         seed=20260827, predict_with_generate=False)
        tr = Seq2SeqTrainer(model=model, args=targs, train_dataset=ds, data_collator=Collator(proc, model.config.decoder_start_token_id))
        last = ckpt_terakhir(a.out); print(f'RESUME dari {last}' if last else 'mulai dari awal', flush=True)
        tr.train(resume_from_checkpoint=last)
        fin = os.path.join(a.out, 'final'); tr.save_model(fin); proc.save_pretrained(fin); open(os.path.join(fin, '.complete'), 'w').write('ok')
        json.dump({'steps': tr.state.global_step, 'log': tr.state.log_history[-8:]}, open(os.path.join(a.out, 'train_info.json'), 'w'), indent=1)
        print(f'SELESAI latih langkah={tr.state.global_step}', flush=True)
        model = tr.model
    model = model.to(dev); model.config.use_cache = True      # eval butuh cache
    if dev == 'cuda': model = model.to(torch.bfloat16)
    w, hyps = wer_dev(model, proc, devrows, dev, a.eval_bs, a.lang, a.maxnew)
    with open(os.path.join(a.out, 'hyp_greedy.tsv'), 'w', encoding='utf-8') as f:
        for r, h in zip(devrows, hyps): f.write(f"{r['id']}\t{h}\n")
    json.dump({'model': nama, 'n': len(devrows), 'wer_greedy': w}, open(os.path.join(a.out, 'eval.json'), 'w'), indent=1)
    print(f'WER greedy dev = {w:.4f}', flush=True); print('SELESAI eval', json.dumps({'greedy': w}), flush=True)


if __name__ == '__main__': main()
