"""51_unduh_whisper.py — unduh Whisper-large-v3 lalu SIMPAN bf16 (separuh ukuran) dengan generation_config yang sudah
dibersihkan (forced_decoder_ids=None, suppress_tokens=[]) supaya main.py v9 bisa memakai language/task apa adanya.
Pakai: 51_unduh_whisper.py <model_id> <dir_keluar>. Tanpa fallback: gagal = exit != 0."""
import sys
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

mid, out = sys.argv[1], sys.argv[2]
m = WhisperForConditionalGeneration.from_pretrained(mid, torch_dtype=torch.bfloat16)   # TANPA-FORWARD: hanya unduh + simpan bf16, tak ada inferensi
p = WhisperProcessor.from_pretrained(mid)
m.generation_config.forced_decoder_ids = None
m.config.forced_decoder_ids = None
m.config.suppress_tokens = []
m.save_pretrained(out)
p.save_pretrained(out)
n = sum(x.numel() for x in m.parameters()) / 1e6
print(f'whisper {mid} disimpan bf16 ke {out} ({n:.0f}M param)', flush=True)
