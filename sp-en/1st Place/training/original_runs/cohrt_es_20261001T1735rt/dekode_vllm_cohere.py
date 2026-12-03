#!/usr/bin/env python3
"""DEKODE Cohere (format resmi) lewat vLLM 0.23 + transformers 4.57.6 (= runtime juri) — prompt = token kontrol PERSIS vllm/model_executor/models/cohere_asr.py
(_get_default_prompt_tokens, language='es'), greedy, max 440 token. Klip > 30 dtk dipotong ≤28 dtk dgn PEMOTONG PAKET (bangun_unit_fn), digabung spasi.
HANYA statistik ke stdout; hyp → TSV '<id>.wav\\t<teks>'. Pakai: dekode_vllm_cohere.py <dir_model> <daftar.jsonl> <keluar.tsv> [maxseq]"""
import json, os, sys, time
os.environ.setdefault('MAX_JOBS', '4'); os.environ.setdefault('FLASHINFER_NVCC_THREADS', '1'); os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false'); os.environ.setdefault('VLLM_USE_FLASHINFER_SAMPLER', '0')
import numpy as np, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bangun_unit_fn import split_audio_into_chunks
# 1 Okt (1720rt FAIL smoke: vLLM memakai spawn ⇒ "start a new process before bootstrapping") — seluruh kerja di main() + guard __main__
def main():
    md, dl, ko = sys.argv[1:4]; MS = int(sys.argv[4]) if len(sys.argv) > 4 else 32
    t0 = time.time()
    _n = sum(1 for l in open(dl, encoding='utf-8') if l.strip())
    if os.path.exists(ko) and sum(1 for l in open(ko, encoding='utf-8') if l.strip()) == _n:   # RESUME: keluaran lengkap ⇒ skip-done (dekode satu batch vLLM, tak ada resume parsial)
        print(f'skip-done {ko} ({_n} baris)', flush=True); return
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(md, trust_remote_code=True)
    PT = ['▁', '<|startofcontext|>', '<|startoftranscript|>', '<|emo:undefined|>', '<|es|>', '<|es|>', '<|pnc|>', '<|noitn|>', '<|notimestamp|>', '<|nodiarize|>']
    ids = tok.convert_tokens_to_ids(PT); assert tok.unk_token_id not in ids, ('token kontrol tak dikenal', ids)
    llm = LLM(model=md, trust_remote_code=True, dtype='bfloat16', gpu_memory_utilization=0.6, max_num_seqs=MS, limit_mm_per_prompt={'audio': 1}, seed=0)
    t_muat = time.time() - t0; sp = SamplingParams(temperature=0.0, max_tokens=440); print(f'DENYUT model dimuat {t_muat:.0f} dtk', flush=True)
    rows = [json.loads(l) for l in open(dl, encoding='utf-8') if l.strip()]
    req, peta = [], []
    for r in rows:
        y, sr = sf.read(r['audio'], dtype='float32'); y = y.mean(1) if y.ndim > 1 else y; assert sr == 16000
        pots = split_audio_into_chunks(y, sr, 28.0) if len(y) / sr > 30.0 else [y]
        for c in pots: req.append({'prompt_token_ids': ids, 'multi_modal_data': {'audio': (np.asarray(c, dtype=np.float32), 16000)}}); peta.append(r['id'])
    print(f'DENYUT {len(req)} unit siap dekode', flush=True); t1 = time.time(); out = llm.generate(req, sp); t_dek = time.time() - t1
    H = {}
    for pid, o in zip(peta, out): H.setdefault(pid, []).append(o.outputs[0].text.strip())
    with open(ko, 'w', encoding='utf-8') as f:
        for r in rows: f.write(f"{r['id']}.wav\t{' '.join(x for x in H.get(r['id'], []) if x)}\n")
    print(f'SELESAI vLLM cohere: {len(rows)} klip · {len(req)} unit · muat {t_muat:.0f} dtk · dekode {t_dek:.0f} dtk · kosong {sum(1 for r in rows if not any(H.get(r["id"], [])))} · maxseq {MS}', flush=True)


if __name__ == '__main__':
    main()
