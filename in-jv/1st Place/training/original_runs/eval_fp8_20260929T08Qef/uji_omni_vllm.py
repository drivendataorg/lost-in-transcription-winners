"""uji_omni_vllm.py — dekode dev 372 dengan vLLM (offline) untuk Qwen3-Omni-30B-A3B-Instruct thinker: ukur LAJU dan kesamaan WER vs jalur HF.
Alasan (user 13 Sep): "mungkin perlu vllm biar cepat dan bisa ensemble nantinya". Jalur HF batch-1 = 5,8 dtk/klip → tes 2.118 klip ≈3,4 jam
> batas 2 jam runtime. vLLM 0.23.0 = versi yang ADA di runtime juri (uv.lock), jadi hasil laju di sini bisa dipakai memproyeksikan runtime.
Prompt = teks chat template HF (processor.apply_chat_template, tokenize=False) + multi_modal_data {"audio": [(array16k, 16000)]} (docs vLLM
multimodal_inputs: audio = tuple (array, sampling_rate)). Greedy (temperature 0), max_tokens 448. Resume per potongan 64 klip. DENYUT per potongan.
Keluaran: hyp_vllm.jsonl, eval_vllm.json {n, wer_resmi, wer_polos, sec_dekode, sec_muat, klip/dtk}. Tanpa fallback senyap.
DOKCEK: vllm registry.py main: "Qwen3OmniMoeForConditionalGeneration" → qwen3_omni_moe_thinker; docs multimodal_inputs (llm.generate dgn
multi_modal_data audio); contoh audio_language_offline.py (limit_mm_per_prompt={'audio': n}, max_model_len, max_num_seqs).
k3/k4/normalize_text: salinan yang sama dengan uji_omni30.py (main.py v10 sha 68cefab7)."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from uji_omni30 import k3, k4, lev, normalize_text, VARIAN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True); ap.add_argument('--dev', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--maxnew', type=int, default=448); ap.add_argument('--chunk', type=int, default=64)
    ap.add_argument('--max_num_seqs', type=int, default=16); ap.add_argument('--max_model_len', type=int, default=8192); ap.add_argument('--gpu_util', type=float, default=0.92)
    ap.add_argument('--varian', default='resmi')
    ap.add_argument('--skip_prof', type=int, default=1, help='skip_mm_profiling: vLLM 0.23.0 membangun cu_seqlens di CPU saat PROFILING encoder MM → "cu_seqlens_q must be on CUDA" (diperbaiki v0.24.0 #44264); lewati profiling = hindari jalur itu')
    ap.add_argument('--mm_attn', default='', help='override backend atensi encoder MM (mis. TORCH_SDPA) bila skip_prof belum cukup')
    # 15 Sep (tuas n-best, resep Nahuatl skor-maks samp_n=8 T=0,7): n_samp>0 → generate KEDUA per potongan dgn sampling; kandidat + logprob kumulatif
    #   disimpan di kunci 'samp' (list {t, lp, ntok}); 'hyp' tetap greedy (angka WER tak berubah). Laju sampling dicatat terpisah (sec_samp).
    ap.add_argument('--n_samp', type=int, default=0); ap.add_argument('--temp', type=float, default=0.7); ap.add_argument('--top_p', type=float, default=1.0)
    ap.add_argument('--seed_samp', type=int, default=14)
    ap.add_argument('--segmen', type=float, default=0.0, help='18 Sep: >0 → klip dipotong ≤segmen dtk (lib_segmen = jalur paket), teks unit digabung per klip; sampel = per unit (samp[i] = gabungan unit i)')
    ap.add_argument('--speed', type=float, default=1.0, help='18 Sep TTA: resample audio ×1/speed (speed perturbation; 1.0 = asli, perilaku lama persis)')
    ap.add_argument('--buang_tag', action='store_true', help='28 Sep (v23-T tahap-1 menulis tag sendiri): buang awalan "language X<asr_text>" di greedy & tiap sampel (= yang wajib dilakukan paket); bawaan mati = lama persis')
    ap.add_argument('--prefix', default='', help='28 Sep (tuas tag Jawa Omni lewat LATIH): awalan PAKSA balasan asisten, mis. "language Javanese<asr_text>" — ditempel setelah chat template (= cara tag Qwen v22); "" = perilaku lama persis')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    import re as _re
    _TAG = _re.compile(r'^\s*language\s+\w+\s*<asr_text>\s*', _re.I)
    bt = (lambda t: _TAG.sub('', t)) if a.buang_tag else (lambda t: t)
    rows = [json.loads(l) for l in open(a.dev, encoding='utf-8') if l.strip()]
    if a.limit: rows = rows[:a.limit]
    import soundfile as sf
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    sysmsg, instr = VARIAN[a.varian]
    proc = AutoProcessor.from_pretrained(a.model)
    t0 = time.time()
    kw = dict(model=a.model, dtype='bfloat16', max_model_len=a.max_model_len, max_num_seqs=a.max_num_seqs, limit_mm_per_prompt={'audio': 1},
              gpu_memory_utilization=a.gpu_util, seed=0, skip_mm_profiling=bool(a.skip_prof))
    if a.mm_attn: kw['mm_encoder_attn_backend'] = a.mm_attn
    print('LLM kwargs:', {k: v for k, v in kw.items() if k != 'model'}, flush=True)
    llm = LLM(**kw)
    sec_muat = time.time() - t0; print(f'vLLM siap {sec_muat:.0f} dtk', flush=True)
    sp = SamplingParams(temperature=0.0, max_tokens=a.maxnew)
    sps = SamplingParams(n=a.n_samp, temperature=a.temp, top_p=a.top_p, max_tokens=a.maxnew, seed=a.seed_samp, logprobs=0) if a.n_samp > 0 else None
    sec_samp = 0.0
    hp = os.path.join(a.out, 'hyp_vllm.jsonl'); sudah = {}
    if os.path.exists(hp):
        for l in open(hp, encoding='utf-8'):
            if l.strip(): d = json.loads(l); sudah[d['id']] = d
        print(f'RESUME: {len(sudah)} klip sudah — dilewati', flush=True)
    todo = [r for r in rows if r['id'] not in sudah]; t1 = time.time(); sec_dekode = 0.0
    with open(hp, 'a', encoding='utf-8') as f:
        for i0 in range(0, len(todo), a.chunk):
            blok = todo[i0:i0 + a.chunk]; inputs = []
            if a.segmen > 0:
                sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kemas')); from lib_segmen import segmen as potong
            unit_of = []   # indeks klip dalam blok utk tiap input (1 klip → ≥1 unit)
            for ri, r in enumerate(blok):
                conv = []
                if sysmsg: conv.append({'role': 'system', 'content': [{'type': 'text', 'text': sysmsg}]})
                conv.append({'role': 'user', 'content': [{'type': 'audio', 'audio': r['audio']}, {'type': 'text', 'text': (r.get('instr') or instr)}]})   # 19 Sep: instr per baris (GER)
                text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False) + a.prefix
                iu = r.get('instr_u')   # 19 Sep (tuas #1 GER pass-2): instruksi PER UNIT (confusion-region dari N-best pass-1); jumlah wajib = jumlah unit
                y, sr = sf.read(r['audio'], dtype='float32'); assert sr == 16000, r['audio']
                if y.ndim > 1: y = y.mean(axis=1)
                if a.speed != 1.0:
                    import numpy as np
                    n2 = int(round(len(y) / a.speed)); y = np.interp(np.linspace(0, len(y) - 1, n2), np.arange(len(y)), y).astype('float32')
                units = potong(y, sr, maks=a.segmen) if a.segmen > 0 else [y]
                if iu is not None: assert len(iu) == len(units), (r['id'], len(iu), len(units))
                for ku, u in enumerate(units):
                    tu = text if iu is None else proc.apply_chat_template(conv[:-1] + [{'role': 'user', 'content': [{'type': 'audio', 'audio': r['audio']}, {'type': 'text', 'text': iu[ku]}]}], add_generation_prompt=True, tokenize=False) + a.prefix
                    inputs.append({'prompt': tu, 'multi_modal_data': {'audio': [(u, sr)]}}); unit_of.append(ri)
            tk = time.time(); outs = llm.generate(inputs, sampling_params=sp, use_tqdm=False); dt = time.time() - tk; sec_dekode += dt
            samp = {}
            # gabung per klip: greedy = teks unit digabung spasi; sampel ke-i = gabungan sampel ke-i tiap unit (= cara paket merakit per unit, lalu per klip)
            G = [[] for _ in blok]
            for o, ri in zip(outs, unit_of): G[ri].append(bt(o.outputs[0].text.replace('\n', ' ').strip()))
            if sps is not None:
                ts = time.time(); outs2 = llm.generate(inputs, sampling_params=sps, use_tqdm=False); dts = time.time() - ts; sec_samp += dts
                S = [[[] for _ in range(a.n_samp)] for _ in blok]; LP = [[0.0] * a.n_samp for _ in blok]; NT = [[0] * a.n_samp for _ in blok]
                for o, ri in zip(outs2, unit_of):
                    assert len(o.outputs) == a.n_samp
                    for i, c in enumerate(o.outputs):
                        S[ri][i].append(bt(c.text.replace('\n', ' ').strip())); LP[ri][i] += float(c.cumulative_logprob or 0.0); NT[ri][i] += len(c.token_ids)
                for ri, r in enumerate(blok):
                    samp[r['id']] = [{'t': ' '.join(x for x in S[ri][i] if x), 'lp': round(LP[ri][i], 3), 'ntok': NT[ri][i]} for i in range(a.n_samp)]
            for ri, (r, o) in enumerate(zip(blok, outs[:len(blok)])):
                hyp = ' '.join(x for x in G[ri] if x); d = {'id': r['id'], 'hyp': hyp, 'sec': round(dt / len(blok), 3), 'n_unit': len(G[ri])}
                if sps is not None: d['samp'] = samp[r['id']]; d['sec_samp'] = round(dts / len(blok), 3)
                if a.segmen > 0:   # 19 Sep (wasit-lipat): kandidat PER UNIT (paket merakit per unit) — u_g[unit], u_s[sampel][unit]
                    d['u_g'] = G[ri]
                    if sps is not None: d['u_s'] = S[ri]
                f.write(json.dumps(d, ensure_ascii=False) + '\n'); sudah[r['id']] = d
            f.flush(); print(f'DENYUT [vllm] {min(i0 + a.chunk, len(todo))}/{len(todo)} ({time.time()-t1:.0f} dtk, potongan {dt:.1f} dtk = {dt/len(blok):.2f} dtk/klip' + (f', sampling {dts/len(blok):.2f} dtk/klip' if sps is not None else '') + ')', flush=True)
    E1 = E2 = N = 0; kosong = 0
    for r in rows:
        h = sudah[r['id']]['hyp']; ref = normalize_text(r['ref'] or '').split()
        if not h.strip(): kosong += 1
        E1 += lev(normalize_text(k4(k3(h))).split(), ref); E2 += lev(normalize_text(h).split(), ref); N += len(ref)
    ev = {'model': a.model, 'n': len(rows), 'varian': a.varian, 'wer_resmi': E1 / max(N, 1), 'wer_polos': E2 / max(N, 1), 'hyp_kosong': kosong,
          'sec_muat': round(sec_muat, 1), 'sec_dekode_sesi_ini': round(sec_dekode, 1), 'klip_sesi_ini': len(todo),
          'sec_per_klip': round(sum(sudah[r['id']]['sec'] for r in rows) / max(len(rows), 1), 3), 'max_num_seqs': a.max_num_seqs,
          'n_samp': a.n_samp, 'temp': a.temp, 'sec_samp_per_klip': round(sum(sudah[r['id']].get('sec_samp', 0) for r in rows) / max(len(rows), 1), 3),
          'klip_dgn_samp': sum(1 for r in rows if sudah[r['id']].get('samp'))}
    json.dump(ev, open(os.path.join(a.out, 'eval_vllm.json'), 'w'), indent=1)
    print('SELESAI', json.dumps(ev), flush=True)


if __name__ == '__main__': main()
