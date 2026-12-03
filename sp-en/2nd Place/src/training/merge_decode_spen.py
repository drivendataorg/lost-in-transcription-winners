#!/usr/bin/env python3
"""Effective-delta LoRA averaging + CT2 conversion + panel decoding (sp-en EN3).

    python scripts/merge_decode_spen.py --name avg_s0_s1 --adapters dirA dirB [--lam 1.0] \
        --out-dir out/ --seg-dir miami16k --eval-segments holdout:a.csv,short:b.csv [--variants es_noprompt]

For each adapter dir (PEFT: adapter_config.json + adapter_model.safetensors) the effective per-module delta
dW = (B @ A) * alpha / r is computed; deltas are averaged, scaled by --lam and added to --base (default openai/whisper-large-v3)
(fp16 base, fp32 arithmetic per tensor). The merged model is converted to CT2 fp16 and decoded with
scripts/eval_fw_spen.py (same batched path as the submission). Merged/CT2 dirs are deleted unless --keep.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def deltas(d: Path) -> dict:
    import torch
    from safetensors.torch import load_file

    cfg = json.load(open(d / "adapter_config.json"))
    scale = cfg["lora_alpha"] / cfg["r"]
    sd = load_file(str(d / "adapter_model.safetensors"))
    out = {}
    for k, a in sd.items():
        if ".lora_A." in k:
            b = sd[k.replace(".lora_A.", ".lora_B.")]
            out[k.replace("base_model.model.", "", 1).replace(".lora_A.weight", ".weight")] = (b.float() @ a.float()) * scale
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--adapters", nargs="+", required=True)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seg-dir", default="")
    ap.add_argument("--eval-segments", default="none", help="name:csv pairs for eval_fw_spen, or 'none'")
    ap.add_argument("--dev-fold", default="none", help="decode this held-out dev fold (eval_fw_spen --fold), or 'none'")
    ap.add_argument("--dev-dir", default="")
    ap.add_argument("--folds", default="")
    ap.add_argument("--variants", default="es_noprompt")
    ap.add_argument("--tmp", default="/tmp/merge_decode")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--base", default="openai/whisper-large-v3")
    a = ap.parse_args(argv)
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    base = WhisperForConditionalGeneration.from_pretrained(a.base, torch_dtype=torch.float16)
    sd = base.state_dict()
    acc: dict = {}  # running sum of effective deltas, one adapter in memory at a time
    for p in a.adapters:
        d = deltas(Path(p))
        for k, v in d.items():
            acc[k] = acc[k] + v if k in acc else v
        del d
    miss = [k for k in acc if k not in sd]
    assert not miss, f"{len(miss)} delta keys not in the base model"
    for k in list(acc):
        sd[k] = (sd[k].float() + a.lam * acc.pop(k) / len(a.adapters)).to(torch.float16)
    ds = None
    base.load_state_dict(sd)
    tmp = Path(a.tmp) / a.name
    hf, ct2 = tmp / "hf", tmp / "ct2"
    shutil.rmtree(tmp, ignore_errors=True)
    base.save_pretrained(hf, safe_serialization=True)
    WhisperProcessor.from_pretrained(a.base).save_pretrained(hf)
    del base, sd, ds
    subprocess.run([str(Path(sys.executable).parent / "ct2-transformers-converter"), "--model", str(hf), "--output_dir", str(ct2), "--quantization", "float16",
                    "--copy_files", "tokenizer.json", "preprocessor_config.json", "--force"], check=True, capture_output=True)
    shutil.rmtree(hf, ignore_errors=True)
    out = Path(a.out_dir) / a.name
    ev = [sys.executable, str(Path(__file__).resolve().parent / "eval_fw_spen.py"), "--model", str(ct2), "--variants", a.variants, "--out-dir", str(out)]
    if a.eval_segments != "none":
        subprocess.run(ev + ["--seg-dir", a.seg_dir, "--eval-segments", a.eval_segments], check=True)
    if a.dev_fold != "none":
        subprocess.run(ev + ["--fold", a.dev_fold, "--dev-dir", a.dev_dir, "--folds", a.folds], check=True)
    out.mkdir(parents=True, exist_ok=True)
    if a.keep:
        shutil.move(str(ct2), str(out / "ct2"))
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"{a.name}: {len(a.adapters)} adapter(s), lambda {a.lam} -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
