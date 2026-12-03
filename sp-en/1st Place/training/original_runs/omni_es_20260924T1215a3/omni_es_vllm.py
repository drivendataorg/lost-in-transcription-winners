"""omni_es_vllm.py — dekode zero-shot Qwen3-Omni-30B-A3B-Instruct lewat vLLM 0.23.0 (= runtime juri) atas manifest es-en → hyp jsonl.
DOKCEK: disalin dari lomba-transkripsi/v2/jobs/uji_omni_vllm.py (LULUS di jv 13 Sep, marker UJI_OMNIVLLM_DONE-20260913T1330vl):
  LLM(..., limit_mm_per_prompt={'audio':1}, skip_mm_profiling=True)  # bug cu_seqlens vLLM 0.23.0 saat profiling encoder MM
  prompt = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False) + multi_modal_data {'audio': [(y,16000)]}
  greedy temperature 0. Penilaian TIDAK di sini (k3/k4 milik jv tak berlaku) → skor resmi es-en dihitung di VPS, termasuk penjaga loop.
RESUME per id (jsonl), DENYUT per potongan. Tanpa fallback senyap."""
import argparse, json, os, sys, time
VARIAN = {
    'resmi': ('', 'Transcribe the audio into text.'),
    'eses': ('You are a speech recognition system.',
             'Transcribe this speech exactly as spoken. The speakers mix Spanish and English; keep every word in the '
             'language it was spoken and do not translate. Output only the transcript, nothing else.'),
}
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True); ap.add_argument('--manifest', required=True, help='dipisah koma')
    ap.add_argument('--outdir', required=True); ap.add_argument('--varian', required=True, help='dipisah koma')
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--maxnew', type=int, default=512); ap.add_argument('--chunk', type=int, default=64)
    ap.add_argument('--max_num_seqs', type=int, default=16); ap.add_argument('--max_model_len', type=int, default=8192); ap.add_argument('--gpu_util', type=float, default=0.90)
    a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True)
    VAR = a.varian.split(','); assert all(v in VARIAN for v in VAR), VAR
    kerja = []   # (varian, set, rows, outpath) — model dimuat SEKALI utk semua (LLM() pertama ±751 dtk JIT di jv)
    for mf in a.manifest.split(','):
        rows, seen = [], set()
        for l in open(mf, encoding='utf-8'):
            if not l.strip(): continue
            r = json.loads(l)
            if r['id'] in seen: continue
            seen.add(r['id']); rows.append(r)
        if a.limit: rows = rows[:a.limit]
        for v in VAR: kerja.append((v, rows[0]['set'], rows, os.path.join(a.outdir, f"hyp_{rows[0]['set']}_{v}.jsonl")))
    sisa = []
    for v, st, rows, op in kerja:
        sudah = set()
        if os.path.exists(op): sudah = {json.loads(l)['id'] for l in open(op, encoding='utf-8') if l.strip()}
        todo = [r for r in rows if r['id'] not in sudah]
        print(f'{st}/{v}: klip={len(rows)} sudah={len(sudah)} sisa={len(todo)}', flush=True)
        if todo: sisa.append((v, st, rows, op, todo))
    if not sisa: print('SELESAI (tak ada sisa)', flush=True); return
    import soundfile as sf
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    proc = AutoProcessor.from_pretrained(a.model)
    t0 = time.time()
    llm = LLM(model=a.model, dtype='bfloat16', max_model_len=a.max_model_len, max_num_seqs=a.max_num_seqs, limit_mm_per_prompt={'audio': 1},
              gpu_memory_utilization=a.gpu_util, seed=0, skip_mm_profiling=True)
    print(f'vLLM siap {time.time()-t0:.0f} dtk', flush=True)
    sp = SamplingParams(temperature=0.0, max_tokens=a.maxnew)
    for v, st, rows, op, todo in sisa:
        sysmsg, instr = VARIAN[v]; t1 = time.time()
        with open(op, 'a', encoding='utf-8') as f:
            for i0 in range(0, len(todo), a.chunk):
                blok = todo[i0:i0 + a.chunk]; inputs = []
                for r in blok:
                    conv = []
                    if sysmsg: conv.append({'role': 'system', 'content': [{'type': 'text', 'text': sysmsg}]})
                    conv.append({'role': 'user', 'content': [{'type': 'audio', 'audio': r['audio']}, {'type': 'text', 'text': instr}]})
                    text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
                    y, sr = sf.read(r['audio'], dtype='float32'); assert sr == 16000, (r['audio'], sr)
                    if y.ndim > 1: y = y.mean(axis=1)
                    inputs.append({'prompt': text, 'multi_modal_data': {'audio': [(y, sr)]}})
                tk = time.time(); outs = llm.generate(inputs, sampling_params=sp, use_tqdm=False); dt = time.time() - tk
                for r, o in zip(blok, outs):
                    f.write(json.dumps({'id': r['id'], 'set': st, 'varian': v, 'hyp': o.outputs[0].text.replace('\n', ' ').strip(),
                                        'sec': round(dt / len(blok), 3)}, ensure_ascii=False) + '\n')
                f.flush(); print(f'DENYUT {st}/{v} {min(i0 + a.chunk, len(todo))}/{len(todo)} ({time.time()-t1:.0f} dtk, {dt/len(blok):.2f} dtk/klip)', flush=True)
        n = len({json.loads(l)['id'] for l in open(op, encoding='utf-8') if l.strip()})
        assert n == len(rows), f'{op}: id {n} != {len(rows)}'
        print(f'SELESAI {st}/{v} n={n} → {op}', flush=True)

if __name__ == '__main__': main()
