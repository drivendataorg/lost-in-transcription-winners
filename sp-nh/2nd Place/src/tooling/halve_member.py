"""Re-save one member's safetensors as fp16 in place (identical inference, half the bytes).

Source: competition code, originally `src/tooling/halve_member.py`; logic unchanged (comments scrubbed, paths adapted to this archive).

Re-save one ensemble member's weights as fp16 safetensors, in place on the ckpt volume.

asr.py always loads members with dtype=float16 on CUDA, so fp32 -> fp16 on disk yields
bit-identical inference tensors while halving download / zip / unzip size.

    modal run src/tooling/halve_member.py --path submission_assets/final5/m_wb
"""

from __future__ import annotations

import modal

import pipeline_lib as lib

app = modal.App("nahuatl-halve-member")
ckpt_vol = modal.Volume.from_name(lib.CKPT_VOLUME)
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.11.0", "safetensors", "numpy>=2.3,<2.5")
         .add_local_python_source("pipeline_lib"))


@app.function(image=image, cpu=4.0, memory=32768, timeout=1800,
              volumes={lib.CKPT_MOUNT: ckpt_vol})
def halve(path: str) -> dict:
    from pathlib import Path

    import torch
    from safetensors.torch import load_file, save_file

    f = Path(lib.CKPT_MOUNT) / path / "model.safetensors"
    before = f.stat().st_size
    sd = load_file(str(f))
    out = {k: (v.half() if v.is_floating_point() else v).contiguous() for k, v in sd.items()}
    save_file(out, str(f), metadata={"format": "pt"})
    ckpt_vol.commit()
    return {"file": str(f), "tensors": len(out), "gb_before": round(before / 1e9, 3),
            "gb_after": round(f.stat().st_size / 1e9, 3),
            "dtypes": sorted({str(v.dtype) for v in out.values()})}


@app.local_entrypoint()
def main(path: str) -> None:
    print(halve.remote(path))
