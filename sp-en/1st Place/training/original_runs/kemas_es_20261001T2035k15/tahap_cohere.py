"""Tahap Cohere (v15, 1 Okt 2026) — Cohere Transcribe 03-2026 (2B AED, Apache-2.0) di-FT penuh di Bangor non-VAL + DS-3 (cohereft_es 1705cf langkah 600;
dev sendiri 9,13), dikonversi ke FORMAT RESMI bf16 (cohrt_es 1735rt) dan didekode GREEDY lewat vLLM 0.23 (runtime juri; model native cohere_asr.py).
Jalur = jobs/cohrt_es/dekode_vllm_cohere.py yang DIUKUR di A100 (vLLM vs HF Δ +0,02 · identik 150/155 · muat 34 dtk · dekode 155 klip 9 dtk).
Prompt = token kontrol PERSIS vllm cohere_asr._get_default_prompt_tokens (language='es'); unit > 30 dtk dipotong ≤28 dtk dgn PEMOTONG PAKET, digabung spasi.
Dijalankan inferensi.py sebagai SUBPROSES (induk sudah menyentuh CUDA); seluruh kerja di main() + guard __main__ (vLLM memilih spawn utk model ini, 1720rt).
Masukan: spec JSON {model, keluar, units:[wav...], maxseq, gpu_util}. Keluaran = JSON daftar teks MENTAH per unit (penjaga loop di induk), ditulis ATOMIK.
Tidak mencetak apa pun tentang data."""
import json, os, sys, time
os.environ.setdefault('MAX_JOBS', '4'); os.environ.setdefault('FLASHINFER_NVCC_THREADS', '1'); os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('VLLM_USE_FLASHINFER_SAMPLER', '0')   # greedy ⇒ sampler PyTorch (hindari JIT FlashInfer, pelajaran tahap_omni)
PT = ['▁', '<|startofcontext|>', '<|startoftranscript|>', '<|emo:undefined|>', '<|es|>', '<|es|>', '<|pnc|>', '<|noitn|>', '<|notimestamp|>', '<|nodiarize|>']


def main():
    spec = json.load(open(sys.argv[1], encoding='utf-8')); t0 = time.time()
    import numpy as np, soundfile as sf
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from parakeet_rt import potong   # pemotong paket (= bangun_unit_fn.split_audio_into_chunks yang diukur)
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(spec['model'], trust_remote_code=True)
    ids = tok.convert_tokens_to_ids(PT); assert tok.unk_token_id not in ids, 'token kontrol Cohere tak dikenal'
    llm = LLM(model=spec['model'], trust_remote_code=True, dtype='bfloat16', gpu_memory_utilization=float(spec.get('gpu_util', 0.6)),
              max_num_seqs=int(spec.get('maxseq', 32)), limit_mm_per_prompt={'audio': 1}, seed=0)
    print(f'[cohere] siap ({time.time()-t0:.0f}s)', flush=True)
    sp = SamplingParams(temperature=0.0, max_tokens=440)
    req, peta = [], []
    for k, p in enumerate(spec['units']):
        y, sr = sf.read(p, dtype='float32'); y = y.mean(1) if y.ndim > 1 else y; assert sr == 16000
        pots = potong(y, sr, 28) if len(y) / sr > 30.0 else [y]
        for c in pots: req.append({'prompt_token_ids': ids, 'multi_modal_data': {'audio': (np.asarray(c, dtype=np.float32), 16000)}}); peta.append(k)
    out = llm.generate(req, sp)
    H = [[] for _ in spec['units']]
    for k, o in zip(peta, out): H[k].append(o.outputs[0].text.strip())
    tmp = spec['keluar'] + '.tmp'; json.dump([' '.join(x for x in h if x) for h in H], open(tmp, 'w', encoding='utf-8'), ensure_ascii=False); os.replace(tmp, spec['keluar'])
    print(f'[cohere] selesai {len(H)} unit ({time.time()-t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
