#!/usr/bin/env python3
"""Store an omniASR CTC model dir's weights as fp16 (for the sp-en submission zip): streams model.safetensors tensor by
tensor (no model instantiation; peak RAM ~ the fp16 payload), copies config.json / lit_vocab.json / lit_preproc.json.
The submission loads it with dtype fp32 + fp16 autocast, like the offline decode (fp32 weights + fp16 autocast), so
only the fp16 rounding of the stored weights differs (checked in the Docker short-panel run vs the offline hyps).

    python scripts/omni_to_fp16.py --src D:/lit-spen-pkg/models/omni_oall_fp32 --out D:/lit-spen-pkg/models/omni-ctc-1b-spen-oall
"""

import argparse
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
src, out = Path(a.src), Path(a.out)
out.mkdir(parents=True, exist_ok=True)
sd = {}
with safe_open(str(src / "model.safetensors"), framework="pt") as f:
    meta = f.metadata() or {}
    for k in f.keys():
        t = f.get_tensor(k)
        sd[k] = t.to(torch.float16).contiguous() if t.is_floating_point() else t
tmp = out / "model.safetensors.tmp"
save_file(sd, str(tmp), metadata={**meta, "format": "pt"})
tmp.replace(out / "model.safetensors")
for n in ("config.json", "lit_vocab.json", "lit_preproc.json"):
    shutil.copy2(src / n, out / n)
print(f"{len(sd)} tensors -> {out / 'model.safetensors'} ({(out / 'model.safetensors').stat().st_size / 1e9:.2f} GB)")
