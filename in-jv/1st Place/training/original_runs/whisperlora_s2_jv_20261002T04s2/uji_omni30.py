"""uji_omni30.py — probe ZERO-SHOT Qwen3-Omni-30B-A3B-Instruct pada dev 372 klip (13 Sep 2026, perintah user "uji model 30b").
Dua varian prompt (satu kenop = prompt; model/dekode sama): 'resmi' = instruksi kartu model, 'jvid' = instruksi campur kode.
Keluaran per varian: hyp_<varian>.jsonl {id, hyp, sec} (RESUME per klip), lalu eval_omni30.json dengan dua ukuran:
  wer_resmi = normalize_text(k4(k3(hyp))) vs normalize_text(ref)  (jalur zip v10)  ·  wer_polos = normalize_text(hyp) vs normalize_text(ref).
Tanpa fallback senyap: gagal = exception = exit != 0. DENYUT tiap 10 klip.
DOKCEK: alur processor/generate disalin dari kartu HF Qwen3-Omni-30B-A3B-Instruct (apply_chat_template → audio array 16 kHz → processor(text=,audio=)
→ generate → batch_decode slice input_len); enable_audio_output=False + return_audio=False dari docs HF qwen3_omni_moe.
qwen-omni-utils TIDAK dipakai (13 Sep: dua run gagal karena dependensinya tak terdeklarasi); audio dibaca soundfile → numpy float32 16 kHz.
k3/k4/_angka2kata/_polos = salinan verbatim main.py v10 (sha 68cefab7f4049949); normalize_text dari latih/lib_teks.py (salinan score resmi)."""
import argparse, json, os, re, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'latih'))
from lib_teks import normalize_text

# ===== salinan verbatim main.py v10 (K3/K4) =====
_SATUAN = ["nol", "satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "delapan", "sembilan"]
def _angka2kata(n):
    if n < 10: return _SATUAN[n]
    if n < 20: return "sepuluh" if n == 10 else ("sebelas" if n == 11 else _SATUAN[n - 10] + " belas")
    if n < 100: p, s = divmod(n, 10); return _SATUAN[p] + " puluh" + (f" {_angka2kata(s)}" if s else "")
    if n < 200: s = n - 100; return "seratus" + (f" {_angka2kata(s)}" if s else "")
    if n < 1000: p, s = divmod(n, 100); return _SATUAN[p] + " ratus" + (f" {_angka2kata(s)}" if s else "")
    if n < 2000: s = n - 1000; return "seribu" + (f" {_angka2kata(s)}" if s else "")
    if n < 1000000: p, s = divmod(n, 1000); return _angka2kata(p) + " ribu" + (f" {_angka2kata(s)}" if s else "")
    return str(n)
_FILLER = {"e", "em", "mm", "hmm"}
def k3(raw):
    out = []
    for t in raw.split():
        low = t.lower(); inti = low.rstrip(",.!?;:") if "..." not in low else low
        if inti in _FILLER and "..." not in low: continue
        if inti == "a...": continue
        pol = low.strip(",.!?;:") if "..." not in low else low
        if re.fullmatch(r"\d+", pol) and int(pol) < 1000000: out.extend(_angka2kata(int(pol)).split()); continue
        m = re.fullmatch(r"(\d+)-(\d+)", pol)
        if m and int(m.group(1)) < 1000000 and int(m.group(2)) < 1000000:
            out.extend((_angka2kata(int(m.group(1))) + " sampai " + _angka2kata(int(m.group(2)))).split()); continue
        out.append(t)
    return " ".join(out)
def _polos(w): return re.sub(r"[^\w']", "", w.replace("...", "")).lower()
def k4(raw):
    ws = [(w.replace("...", "") if w.endswith("...") and _polos(w) not in _FILLER and _polos(w) else w) for w in raw.split()]
    out = [w for w in ws if _polos(w) not in _FILLER]
    return " ".join(out) if out else raw
# ===== akhir salinan =====

VARIAN = {
    'resmi': ('', 'Transcribe the audio into text.'),
    'jvid': ('You are a speech recognition system.',
             'Transcribe this speech exactly as spoken. The speakers mix Indonesian and Javanese; keep every word in the '
             'language it was spoken and do not translate. Output only the transcript, nothing else.'),
    # 27 Sep (v23 lengan C, padanan tag Jawa Qwen di v22): SATU perubahan dari 'jvid' — prior bahasa condong Jawa; sisanya identik.
    'jawa': ('You are a speech recognition system.',
             'Transcribe this speech exactly as spoken. The speakers mostly speak Javanese, mixed with Indonesian; keep every word in the '
             'language it was spoken and do not translate. Output only the transcript, nothing else.'),
    # 1 Okt (tuas T): cermin 'jawa' dgn Indonesia dominan; DILATIH lewat kolom instr s2 (bukan instruksi dekode saja seperti lengan C).
    'indo': ('You are a speech recognition system.',
             'Transcribe this speech exactly as spoken. The speakers mostly speak Indonesian, mixed with Javanese; keep every word in the '
             'language it was spoken and do not translate. Output only the transcript, nothing else.'),
}


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1): cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True); ap.add_argument('--dev', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--maxnew', type=int, default=448)
    ap.add_argument('--varian', default='resmi,jvid')
    ap.add_argument('--adapter', default='', help='dir adapter peft (LoRA) hasil 70_sft_omni.py → digabung (merge) ke thinker sebelum dekode')
    ap.add_argument('--bs', type=int, default=1, help='ukuran batch dekode (>1: padding kiri; utk mengukur laju runtime)')
    ap.add_argument('--experts', default='', help='experts_implementation transformers≥5 (grouped_mm); kosong = bawaan')
    ap.add_argument('--attn', default='flash_attention_2', help='attn_implementation: sdpa | flash_attention_2 (wheel prebuilt mjun0812 v0.9.4 torch2.11)')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    rows = [json.loads(l) for l in open(a.dev, encoding='utf-8') if l.strip()]
    if a.limit: rows = rows[:a.limit]
    for r in rows: assert os.path.exists(r['audio']), r['audio']
    import torch, numpy as np, soundfile as sf
    from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
    def muat_audio(p):   # pengganti process_mm_info (paket qwen-omni-utils dibuang: dependensi tak terdeklarasi); wav 16 kHz mono float32
        y, sr = sf.read(p, dtype='float32'); assert sr == 16000, (p, sr)
        return y.mean(axis=1) if y.ndim > 1 else y
    t0 = time.time()
    processor = Qwen3OmniMoeProcessor.from_pretrained(a.model)
    kw_model = dict(dtype=torch.bfloat16, device_map='cuda', enable_audio_output=False, attn_implementation=a.attn)
    if a.attn == 'flash_attention_2': import flash_attn; print('flash_attn', flash_attn.__version__, flush=True)
    if a.experts: kw_model['experts_implementation'] = a.experts   # transformers ≥5: grouped_mm (lihat 70_sft_omni.py); 4.57: kosongkan
    model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(a.model, **kw_model).eval()
    if a.experts:
        cfg_txt = model.thinker.config.text_config if hasattr(model.thinker.config, 'text_config') else model.thinker.config
        impl = getattr(cfg_txt, '_experts_implementation', None); print(f'experts_implementation diminta={a.experts} config={impl}', flush=True); assert impl == a.experts, impl
    if a.adapter:
        from peft import PeftModel
        assert os.path.exists(os.path.join(a.adapter, 'adapter_config.json')), a.adapter
        # 13 Sep (NeMo AutoModel): adapter NeMo memakai kunci "base_model.model.thinker.…" (state_dict_adapter.to_hf) → dipasang ke model PENUH;
        # adapter 70_sft_omni.py memakai kunci relatif thinker → dipasang ke model.thinker. Dibaca dari kunci safetensors, bukan ditebak.
        from safetensors import safe_open
        with safe_open(os.path.join(a.adapter, 'adapter_model.safetensors'), 'pt') as f: kunci = list(f.keys())
        assert kunci, 'adapter kosong'
        if any('.thinker.' in k for k in kunci[:50]):
            pm = PeftModel.from_pretrained(model, a.adapter); model = pm.merge_and_unload(); tempat = 'model penuh (kunci berawalan thinker)'
        else:
            pm = PeftModel.from_pretrained(model.thinker, a.adapter); model.thinker = pm.merge_and_unload(); tempat = 'thinker'
        n_lora = sum(1 for k in kunci if 'lora_' in k); print(f'adapter LoRA digabung dari {a.adapter} ke {tempat}: {len(kunci)} tensor, {n_lora} lora_*; contoh {kunci[0]}', flush=True)
        assert n_lora > 0, 'tidak ada tensor lora_* di adapter'
    model.generation_config.pad_token_id = processor.tokenizer.pad_token_id   # higiene log: matikan peringatan "Setting pad_token_id" tiap generate
    if a.bs > 1: processor.tokenizer.padding_side = 'left'
    print(f'model siap {time.time()-t0:.0f} dtk · VRAM {torch.cuda.memory_allocated()/2**30:.1f} GiB · param {sum(p.numel() for p in model.parameters())/1e9:.1f} B · bs {a.bs}', flush=True)
    hasil = {'model': a.model, 'adapter': a.adapter, 'bs': a.bs, 'n': len(rows), 'varian': {}}
    for nama in a.varian.split(','):
        sysmsg, instr = VARIAN[nama]
        hp = os.path.join(a.out, f'hyp_{nama}.jsonl'); sudah = {}
        if os.path.exists(hp):
            for l in open(hp, encoding='utf-8'):
                if l.strip(): d = json.loads(l); sudah[d['id']] = d
            print(f'[{nama}] RESUME: {len(sudah)} klip sudah — dilewati', flush=True)
        todo = [r for r in rows if r['id'] not in sudah]; t1 = time.time(); n = 0
        todo.sort(key=lambda r: -int(r.get('duration', 0)))   # batch: klip sepanjang mirip berdampingan (padding minimal)
        with open(hp, 'a', encoding='utf-8') as f:
            for i0 in range(0, len(todo), a.bs):
                blok = todo[i0:i0 + a.bs]; texts = []; audios = []
                for r in blok:
                    conv = []
                    if sysmsg: conv.append({'role': 'system', 'content': [{'type': 'text', 'text': sysmsg}]})
                    conv.append({'role': 'user', 'content': [{'type': 'audio', 'audio': r['audio']}, {'type': 'text', 'text': instr}]})
                    texts.append(processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)); audios.append(muat_audio(r['audio']))
                inputs = processor(text=texts, audio=audios, return_tensors='pt', padding=True, use_audio_in_video=False)
                inputs = inputs.to(model.device).to(model.dtype)
                tk = time.time()
                with torch.no_grad():
                    g = model.generate(**inputs, max_new_tokens=a.maxnew, do_sample=False, return_audio=False, thinker_return_dict_in_generate=True)
                seq = g.sequences if hasattr(g, 'sequences') else (g[0] if isinstance(g, (tuple, list)) else g)
                if hasattr(seq, 'sequences'): seq = seq.sequences
                hyps = processor.batch_decode(seq[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True, clean_up_tokenization_spaces=False)
                sec = round((time.time() - tk) / len(blok), 2)
                for r, hyp in zip(blok, hyps):
                    hyp = hyp.replace('\n', ' ').strip(); d = {'id': r['id'], 'hyp': hyp, 'sec': sec}
                    f.write(json.dumps(d, ensure_ascii=False) + '\n'); sudah[r['id']] = d; n += 1
                f.flush()
                if (i0 // a.bs) % max(1, 10 // a.bs) == 0 or n == len(todo): print(f'DENYUT [{nama}] {n}/{len(todo)} ({time.time()-t1:.0f} dtk, {sec} dtk/klip, {len(hyp.split())} kata)', flush=True)
        # eval
        E1 = E2 = N = 0; kosong = 0
        for r in rows:
            h = sudah[r['id']]['hyp']; ref = normalize_text(r['ref'] or '').split()
            if not h.strip(): kosong += 1
            E1 += lev(normalize_text(k4(k3(h))).split(), ref); E2 += lev(normalize_text(h).split(), ref); N += len(ref)
        hasil['varian'][nama] = {'n': len(rows), 'wer_resmi': E1 / max(N, 1), 'wer_polos': E2 / max(N, 1), 'hyp_kosong': kosong,
                                 'sec_total': round(sum(sudah[r['id']]['sec'] for r in rows), 1)}
        print(f'[{nama}] n={len(rows)} WER resmi={E1/max(N,1):.4f} polos={E2/max(N,1):.4f} kosong={kosong}', flush=True)
        json.dump(hasil, open(os.path.join(a.out, 'eval_omni30.json'), 'w'), indent=1)
    print('SELESAI', json.dumps(hasil['varian']), flush=True)


if __name__ == '__main__': main()
