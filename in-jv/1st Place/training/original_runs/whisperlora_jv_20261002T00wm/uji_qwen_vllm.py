"""uji_qwen_vllm.py — Qwen3-ASR-1.7B GREEDY lewat backend vLLM 0.23 (plugin qwen_asr 0.0.6, Qwen3ASRModel.LLM) di dev 372: LAJU dan KESAMAAN WER thd greedy transformers.
Tujuan (15 Sep 21:50, goal "sekecil mungkin, muat platform, tanpa memotong keunggulan"): tahap Qwen v13 (2 model greedy) lewat vLLM agar murah waktu → ruang utk Omni N24/+model.
Pembanding (eval_dev.py transformers greedy, language Indonesian): t1 0910t1 0,2039 · t1 0720t1 podcast 0,2022 (marker T1_TEKS_DONE). Gerbang: |ΔWER| ≤0,3 poin & laju ≪ transformers.
DOKCEK: main_vllm.py K2b (28 Agu: plugin qwen_asr 0.0.6 + vllm 0.23 memuat & mendekode; prompt = w._build_text_prompt(context="", force_language); input
{"prompt", "multi_modal_data": {"audio": [wav]}}; greedy = w.model.generate(inputs, SamplingParams(temperature=0)); teks dibersihkan sesudah "<asr_text>").
Proses ini TIDAK menyentuh CUDA sebelum LLM() (insiden fork CUDA K2/k1). Keluaran: <out>/hyp_<nama>.tsv + eval.json {nama: {wer, sec_per_klip, sec_muat}}."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--models', required=True, help='nama=dir,...'); ap.add_argument('--dev', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--chunk', type=int, default=128); ap.add_argument('--max_num_seqs', type=int, default=128)
    ap.add_argument('--gpu_util', type=float, default=0.45); ap.add_argument('--stage', default='')
    ap.add_argument('--segmen', type=float, default=0.0, help='>0: klip dipotong ≤segmen dtk (lib_segmen, = jalur paket v13/v14); teks potongan digabung per klip')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    if a.stage:   # satu model per SUBPROSES (vLLM tak bisa dimuat ulang bersih dalam proses yang sama)
        nama, mdir = a.stage.split('=', 1); jalan_satu(nama, mdir, a); return
    import subprocess
    hasil = {}
    for ent in a.models.split(','):
        nama, mdir = ent.split('=', 1)
        rc = subprocess.run([sys.executable, os.path.abspath(__file__), '--models', a.models, '--dev', a.dev, '--out', a.out, '--limit', str(a.limit), '--chunk', str(a.chunk),
                             '--max_num_seqs', str(a.max_num_seqs), '--gpu_util', str(a.gpu_util), '--segmen', str(a.segmen), '--stage', ent]).returncode
        assert rc == 0, f'model {nama} gagal rc={rc}'
        hasil[nama] = json.load(open(os.path.join(a.out, f'eval_{nama}.json')))
    json.dump(hasil, open(os.path.join(a.out, 'eval.json'), 'w'), indent=1); print('SELESAI', json.dumps(hasil), flush=True)

def jalan_satu(nama, mdir, a):
    import soundfile as sf
    from uji_omni30 import k3, k4, lev, normalize_text
    from qwen_asr import Qwen3ASRModel
    from vllm import SamplingParams
    rows = [json.loads(l) for l in open(a.dev, encoding='utf-8') if l.strip()]
    if a.limit: rows = rows[:a.limit]
    t = time.time()
    w = Qwen3ASRModel.LLM(model=mdir, max_inference_batch_size=a.chunk, max_new_tokens=448, dtype='bfloat16', gpu_memory_utilization=a.gpu_util,
                          max_num_seqs=a.max_num_seqs, limit_mm_per_prompt={'audio': 1}, seed=0)
    sec_muat = time.time() - t; print(f'[{nama}] vLLM siap {sec_muat:.0f} dtk', flush=True)
    prompt = w._build_text_prompt(context='', force_language='Indonesian')
    sp = SamplingParams(temperature=0.0, max_tokens=448)
    def bersih(x):
        x = x.split('<asr_text>')[-1]
        for tok in ('<|im_end|>', '<|endoftext|>', '<|im_start|>'): x = x.replace(tok, ' ')
        return x.replace('\n', ' ').strip()
    hyp = {}; t1 = time.time()
    # 17 Sep 22:35 (uji 89 rancu: hyp 2225qv klip UTUH vs transformers ≤28 dtk): --segmen → unit ≤segmen dtk persis lib_segmen jalur paket, teks digabung per klip
    if a.segmen > 0:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kemas')); from lib_segmen import segmen as potong
    U = []   # (id klip, audio unit)
    UNIT = {}   # 19 Sep (wasit-lipat): teks PER UNIT berurutan (paket merakit per unit)
    for r in rows:
        y, sr = sf.read(r['audio'], dtype='float32'); assert sr == 16000, r['audio']
        if y.ndim > 1: y = y.mean(axis=1)
        for seg in (potong(y, sr, maks=a.segmen) if a.segmen > 0 else [y]): U.append((r['id'], seg))
    print(f'[{nama}] unit {len(U)} dari {len(rows)} klip (segmen={a.segmen})', flush=True)
    for i0 in range(0, len(U), a.chunk):
        blok = U[i0:i0 + a.chunk]
        outs = w.model.generate([{'prompt': prompt, 'multi_modal_data': {'audio': [y]}} for _, y in blok], sampling_params=sp, use_tqdm=False)
        for (cid, _), o in zip(blok, outs): hyp[cid] = (hyp.get(cid, '') + ' ' + bersih(o.outputs[0].text)).strip(); UNIT.setdefault(cid, []).append(bersih(o.outputs[0].text))
        print(f'DENYUT [{nama}] {min(i0 + a.chunk, len(U))}/{len(U)} unit ({time.time()-t1:.0f} dtk)', flush=True)
    for r in rows: hyp.setdefault(r['id'], '')
    sec = time.time() - t1
    with open(os.path.join(a.out, f'hyp_{nama}.tsv'), 'w', encoding='utf-8') as f:
        for k, v in hyp.items(): f.write(f'{k}\t{v}\n')
    with open(os.path.join(a.out, f'unit_{nama}.jsonl'), 'w', encoding='utf-8') as f:
        for r in rows: f.write(json.dumps({'id': r['id'], 'u': UNIT.get(r['id'], [])}, ensure_ascii=False) + '\n')
    E1 = E2 = N = 0; kosong = 0
    for r in rows:
        h = hyp[r['id']]; ref = normalize_text(r['ref'] or '').split(); kosong += (not h.strip())
        E1 += lev(normalize_text(h).split(), ref); E2 += lev(normalize_text(k4(k3(h))).split(), ref); N += len(ref)
    ev = {'n': len(rows), 'wer_polos': round(E1 / max(N, 1), 4), 'wer_k3k4': round(E2 / max(N, 1), 4), 'kosong': kosong, 'sec_per_klip': round(sec / max(len(rows), 1), 4), 'sec_muat': round(sec_muat, 1)}
    json.dump(ev, open(os.path.join(a.out, f'eval_{nama}.json'), 'w'), indent=1); print(f'[{nama}] SELESAI {json.dumps(ev)}', flush=True)

if __name__ == '__main__':
    main()
