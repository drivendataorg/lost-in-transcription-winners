#!/usr/bin/env python3
"""fp8_smoke.py — SMOKE untuk jalur FP8: kuantisasi model MoE MUNGIL (bobot acak) memakai resep yang SAMA PERSIS
dengan fp8_omni.py, lalu jalankan gerbang verifikasi yang sama. Tujuannya membuktikan pustaka + resep + gerbang
bekerja di mesin ini dalam ±2 menit, sebelum 60 GB dibakar selama ±1 jam.
Pelajaran berulang kita: alat gagal di menit ke-50, bukan menit ke-1 — jadi bukti kecil harus datang lebih dulu.
Pakai: fp8_smoke.py <dir keluaran>
"""
import json, os, sys, time
from pathlib import Path

OUT = Path(sys.argv[1]); T0 = time.time()
def log(*a): print(f"[{time.time()-T0:6.1f}s]", *a, flush=True)

import torch
from transformers import AutoConfig, AutoModelForCausalLM
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier

# MoE mungil: arsitektur sekelas (expert + gate router) supaya daftar `ignore` benar-benar teruji, bukan model padat biasa.
SKEMA = os.environ.get("SKEMA", "FP8_DYNAMIC")   # 1 Okt: W4A16 (int4 grup 128, RTN tanpa kalibrasi) — dimensi kelipatan 128 agar grup sah
W4 = SKEMA == "W4A16"; HD, ID, MD = (128, 256, 128) if W4 else (64, 128, 64)
qd = lambda k, d: k.endswith("weight_packed") if W4 else ("F8" in d or "FLOAT8" in d)   # "terkuantisasi" per skema
cfg = AutoConfig.for_model("qwen3_moe", hidden_size=HD, intermediate_size=ID, moe_intermediate_size=MD,
                           num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                           num_experts=4, num_experts_per_tok=2, vocab_size=512, max_position_embeddings=128)
model = AutoModelForCausalLM.from_config(cfg).to(torch.bfloat16)
n_par = sum(p.numel() for p in model.parameters())
log(f"model mungil siap: {type(model).__name__}, {n_par/1e6:.2f} M parameter")

IGNORE = ["lm_head", "re:.*lm_head.*", "re:.*audio_tower.*", "re:.*visual.*", "re:.*mlp\\.gate$", "re:.*mlp\\.gate\\..*"]
recipe = QuantizationModifier(targets="Linear", scheme=SKEMA, ignore=IGNORE); log(f"skema {SKEMA}")
OUT.mkdir(parents=True, exist_ok=True)
oneshot(model=model, recipe=recipe, output_dir=str(OUT))
log("oneshot selesai")

# ---- gerbang yang sama dengan fp8_omni.py ----
c = json.load(open(OUT / "config.json", encoding="utf-8"))
qc = c.get("quantization_config") or (c.get("text_config", {}) or {}).get("quantization_config")
assert qc, "config keluaran tanpa quantization_config"
log(f"quantization_config ada: {json.dumps(qc)[:160]}")

from safetensors import safe_open
fp8 = lain = 0; contoh_fp8 = contoh_lain = None
for f in sorted(OUT.glob("*.safetensors")):
    with safe_open(str(f), framework="pt") as h:
        for k in h.keys():
            d = str(h.get_slice(k).get_dtype()).upper()
            if qd(k, d): fp8 += 1; contoh_fp8 = contoh_fp8 or k
            else:
                lain += 1
                if "gate" in k or "lm_head" in k: contoh_lain = contoh_lain or k
assert fp8 > 0, "tak ada tensor float8 → resep tidak bekerja"
log(f"tensor fp8={fp8} · non-fp8={lain} | contoh fp8: {contoh_fp8} | contoh dikecualikan: {contoh_lain}")

# gate router & lm_head WAJIB tetap non-FP8 (kalau ikut terkuantisasi, pemilihan expert & kepala bahasa rusak)
with safe_open(str(sorted(OUT.glob('*.safetensors'))[0]), framework="pt") as h:
    kunci = list(h.keys())
for k in kunci:
    if k.endswith("mlp.gate.weight") or "lm_head" in k:
        with safe_open(str(sorted(OUT.glob('*.safetensors'))[0]), framework="pt") as h:
            d = str(h.get_slice(k).get_dtype()).upper()
        assert not qd(k, d), f"{k} IKUT terkuantisasi padahal dikecualikan (dtype {d})"
log("gate router & lm_head tetap non-FP8 (pengecualian bekerja)")
n_exp = sum(1 for k in kunci if "expert" in k and qd(k, str(safe_open(str(sorted(OUT.glob('*.safetensors'))[0]), framework='pt').get_slice(k).get_dtype()).upper()))
log(f"tensor expert ber-FP8: {n_exp}")
assert n_exp > 0, "expert MoE tidak terkuantisasi di smoke → jalur MoE belum benar (perbaiki SEBELUM 60 GB)"
print("SMOKE-FP8-OK", flush=True)
