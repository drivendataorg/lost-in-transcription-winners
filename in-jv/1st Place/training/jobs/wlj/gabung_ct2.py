#!/usr/bin/env python3
"""[jv 2 Okt: SALINAN apa adanya track-spanglish/jobs/whisperft_es/gabung_ct2.py; + penanda TANPA-FORWARD utk gerbang K7] Gabung adapter LoRA Whisper ke model dasar (float32, lalu simpan float16) → konversi CTranslate2 float16 (= format aset paket `whisper_lv3`,
dimuat faster-whisper 1.2.1 compute_type float16). Gerbang: berkas CT2 lengkap (model.bin, config.json, vocabulary.json, tokenizer.json,
preprocessor_config.json) + num_mel_bins 128. Pakai: gabung_ct2.py --model DIR_DASAR --adapter DIR --out DIR_CT2"""
import argparse, json, os, shutil, subprocess, sys, time
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from peft import PeftModel
ap = argparse.ArgumentParser(); [ap.add_argument(f'--{k}', required=True) for k in ('model', 'adapter', 'out')]; a = ap.parse_args()
t0 = time.time(); tmp = a.out.rstrip('/') + '_hf'
if os.path.exists(os.path.join(a.out, 'model.bin')): print(f'SELESAI (sudah ada) {a.out}'); sys.exit(0)
m = WhisperForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.float32)   # TANPA-FORWARD (lebur LoRA + simpan; tanpa inferensi)
m = PeftModel.from_pretrained(m, a.adapter).merge_and_unload()
assert not any('lora' in n for n, _ in m.named_parameters()), 'sisa parameter LoRA setelah merge'
m = m.to(torch.float16); m.save_pretrained(tmp, safe_serialization=True); WhisperProcessor.from_pretrained(a.model).save_pretrained(tmp)
print(f'gabung selesai ({time.time()-t0:.0f}s) → {tmp}', flush=True)
shutil.rmtree(a.out, ignore_errors=True)
cmd = [os.path.join(os.path.dirname(sys.executable), 'ct2-transformers-converter'), '--model', tmp, '--output_dir', a.out, '--quantization', 'float16',
       '--copy_files', 'tokenizer.json', 'preprocessor_config.json']
subprocess.run(cmd, check=True)
for f in ('model.bin', 'config.json', 'vocabulary.json', 'tokenizer.json', 'preprocessor_config.json'):
    assert os.path.getsize(os.path.join(a.out, f)) > 0, f'CT2 tanpa {f}'
assert json.load(open(os.path.join(a.out, 'preprocessor_config.json')))['feature_size'] == 128, 'num_mel_bins bukan 128'
shutil.rmtree(tmp)
print(f'SELESAI CT2 {a.out} ({time.time()-t0:.0f}s) model.bin {os.path.getsize(os.path.join(a.out, "model.bin"))/1e9:.2f} GB', flush=True)
