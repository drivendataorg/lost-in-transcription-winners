"""Dekode beam-search + n-best Qwen3-ASR → TSV (nama\tperingkat\tteks). RESUME per klip, DENYUT tiap batch.
DOKCEK: jalur HF langsung (bukan .transcribe) = lomba-transkripsi/v2/jobs/kemas/main.py jv yang LULUS runtime resmi & papan:
  prompt = processor.apply_chat_template([sys,user-audio], add_generation_prompt=True) + 'language X<asr_text>';
  model.generate(**inputs, max_new_tokens, num_beams=B, num_return_sequences=B, do_sample=False, length_penalty=1.0);
  keluaran dipotong dari panjang prompt lalu batch_decode. Di jv beam-8 memberi 0,2175 → 0,1952 (greedy → beam-8)."""
import argparse, os, time
import numpy as np, torch, soundfile as sf
ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--wav', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--lang', default='none'); ap.add_argument('--beams', type=int, default=8); ap.add_argument('--nbest', type=int, default=8)
ap.add_argument('--batch', type=int, default=4); ap.add_argument('--maxnew', type=int, default=1024); ap.add_argument('--limit', type=int, default=0)
a = ap.parse_args(); LANG = None if a.lang.lower() == 'none' else a.lang
def log(*x): print(f'[{time.strftime("%H:%M:%S")}]', *x, flush=True)
files = sorted(f for f in os.listdir(a.wav) if f.endswith('.wav'))
if a.limit: files = files[:a.limit]
have = {l.split('\t')[0] for l in open(a.out, encoding='utf-8')} if os.path.exists(a.out) else set()
todo = [f for f in files if f not in have]
log(f'model={a.model} lang={LANG} beams={a.beams} nbest={a.nbest} klip={len(files)} sisa={len(todo)}')
if not todo: log('SELESAI (tak ada sisa)'); raise SystemExit(0)
assert torch.cuda.is_available(), 'CUDA tidak tersedia'
from qwen_asr import Qwen3ASRModel
w = Qwen3ASRModel.from_pretrained(a.model, dtype=torch.bfloat16, device_map='cuda'); model, proc = w.model, w.processor; model.eval()
msgs = [{'role': 'system', 'content': ''}, {'role': 'user', 'content': [{'type': 'audio', 'audio': ''}]}]
prompt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False) + (f'language {LANG}<asr_text>' if LANG else '')
log(f'prompt ...{prompt[-60:]!r}')
t0 = time.time(); n_klip = 0
with open(a.out, 'a', encoding='utf-8') as o:
    for i in range(0, len(todo), a.batch):
        seg = todo[i:i + a.batch]; wavs = []
        for f in seg:
            y, sr = sf.read(os.path.join(a.wav, f), dtype='float32'); assert sr == 16000, f
            wavs.append(y.mean(axis=1) if y.ndim > 1 else y)
        inputs = proc(text=[prompt] * len(seg), audio=wavs, return_tensors='pt', padding=True).to(model.device).to(model.dtype)
        plen = inputs['input_ids'].shape[1]
        with torch.no_grad():
            g = model.generate(**inputs, max_new_tokens=a.maxnew, num_beams=a.beams, num_return_sequences=a.nbest, do_sample=False, length_penalty=1.0)
        txt = [t.replace('\n', ' ').replace('\t', ' ').strip() for t in proc.batch_decode(g.sequences[:, plen:], skip_special_tokens=True, clean_up_tokenization_spaces=False)]
        assert len(txt) == len(seg) * a.nbest, (len(txt), len(seg), a.nbest)
        for j, f in enumerate(seg):
            for r in range(a.nbest): o.write(f'{f}\t{r}\t{txt[j * a.nbest + r]}\n')
        o.flush(); n_klip += len(seg)
        if (i // a.batch) % 5 == 0: log(f'DENYUT {n_klip}/{len(todo)} klip ({time.time()-t0:.0f}s)')
n = len({l.split(chr(9))[0] for l in open(a.out, encoding='utf-8')}); assert n == len(files), f'klip {n} != {len(files)}'
log(f'SELESAI klip={n} baris={sum(1 for _ in open(a.out, encoding="utf-8"))} → {a.out}')
