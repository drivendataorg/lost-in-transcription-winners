#!/usr/bin/env python3
"""uji_teachforce.py — beri NILAI QWEN pada tiap hipotesis (teacher-forcing), untuk menguji dugaan:
kalimat RAKITAN tidak punya nilai Qwen, dan itulah yang membuat pemilih jenuh.

Keluaran per klip: jumlah logprob + jumlah token untuk tiap hipotesis (cand0 / poros / rakitan).
Normalisasi panjang & ambang penerimaan diputuskan BELAKANGAN di CPU — skrip ini hanya mengumpulkan angka.

Pakai: uji_teachforce.py --dump rakitan_dev.jsonl --dev $LIT_DATA/manifest/dev_all.jsonl --model $LIT_DATA/models/base --out hasil.jsonl
"""
import argparse, json, math, os, sys, time
import torch, librosa, soundfile as sf
from qwen_asr import Qwen3ASRModel

ap = argparse.ArgumentParser()
ap.add_argument('--dump', required=True); ap.add_argument('--dev', required=True)
ap.add_argument('--model', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--lang', default='Indonesian'); ap.add_argument('--limit', type=int, default=0)

def patch_outer_forward(model):
    cls = type(model)
    if getattr(cls, '_forward_patched', False): return
    assert hasattr(model, 'thinker') and hasattr(model.thinker, 'forward'), 'model tanpa .thinker.forward'
    def forward(self, input_ids=None, attention_mask=None, input_features=None, feature_attention_mask=None, labels=None, **kw):
        return self.thinker.forward(input_ids=input_ids, attention_mask=attention_mask, input_features=input_features,
                                    feature_attention_mask=feature_attention_mask, labels=labels, **kw)
    cls.forward = forward; cls._forward_patched = True

def main():
    a = ap.parse_args()
    dev = {}
    for l in open(a.dev, encoding='utf-8'):
        if l.strip():
            d = json.loads(l); dev[d['id']] = d
    dump = [json.loads(l) for l in open(a.dump, encoding='utf-8') if l.strip()]
    if a.limit: dump = dump[:a.limit]
    print(f'klip: {len(dump)} · model: {a.model}', flush=True)

    w = Qwen3ASRModel.from_pretrained(a.model, dtype=torch.bfloat16, device_map='cuda')
    model, proc = w.model, w.processor; patch_outer_forward(model); model.eval()
    msgs = [{'role': 'system', 'content': ''}, {'role': 'user', 'content': [{'type': 'audio', 'audio': ''}]}]
    base_prompt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False) + (f'language {a.lang}<asr_text>' if a.lang else '')
    print('prompt siap', flush=True)

    # RESUME (skip-done): klip yang sudah ada di berkas keluaran tak diulang — job ini bisa mati
    # di tengah (eviksi) dan melanjutkan dari yang terakhir tanpa mengulang kerja GPU.
    sudah = set()
    if os.path.exists(a.out):
        for l in open(a.out, encoding='utf-8'):
            if l.strip():
                try: sudah.add(json.loads(l)['id'])
                except Exception: pass
        print(f'resume: {len(sudah)} klip sudah dinilai, dilewati', flush=True)
    keluar = open(a.out, 'a', encoding='utf-8'); T0 = time.time()
    for i, d in enumerate(dump):
        dd = dev.get(d['id'])
        if d['id'] in sudah: continue
        if not dd: print(f"  LEWATI {d['id']}: tak ada di dev", flush=True); continue
        y, _ = librosa.load(dd['audio'], sr=16000, mono=True)
        rec = {'id': d['id']}
        for nm in ('cand0', 'poros', 'rakitan'):
            txt = d.get(nm) or ''
            if not txt: rec[nm + '_lp'] = None; rec[nm + '_n'] = 0; continue
            fi = proc(text=[base_prompt + txt], audio=[y], return_tensors='pt', padding=True, truncation=False)
            pi = proc(text=[base_prompt], audio=[y], return_tensors='pt', padding=True, truncation=False)
            plen = int(pi['attention_mask'].sum(dim=1)[0])
            ids = fi['input_ids'][0]; am = fi['attention_mask'][0]
            pos = am.nonzero(as_tuple=True)[0]
            tgt = pos[plen:]                                  # token target saja (padding KIRI)
            with torch.no_grad():
                o = model(input_ids=fi['input_ids'].to(model.device),
                          attention_mask=fi['attention_mask'].to(model.device),
                          input_features=fi['input_features'].to(model.device).to(model.dtype),
                          feature_attention_mask=fi['feature_attention_mask'].to(model.device))
            lg = o.logits[0].float()
            lp = torch.log_softmax(lg, dim=-1)
            idx = tgt.to(lp.device)
            if len(idx) == 0: rec[nm + '_lp'] = None; rec[nm + '_n'] = 0; continue
            # logprob token ke-t diambil dari posisi t-1 (prediksi berikutnya)
            # id token harus dipindah ke perangkat yang SAMA dengan logits — indeks di GPU untuk menunjuk
            # tensor di CPU melempar RuntimeError (insiden smoke 13 Sep 00:37).
            ids_dev = ids.to(lp.device)
            amb = lp[idx - 1][torch.arange(len(idx), device=lp.device), ids_dev[idx]]
            rec[nm + '_lp'] = float(amb.sum()); rec[nm + '_n'] = int(len(idx))
        keluar.write(json.dumps(rec, ensure_ascii=False) + '\n'); keluar.flush()
        if (i + 1) % 25 == 0: print(f'  {i+1}/{len(dump)} · {time.time()-T0:.0f} dtk', flush=True)
    keluar.close(); print(f'SELESAI {len(dump)} klip → {a.out}', flush=True)

main()
