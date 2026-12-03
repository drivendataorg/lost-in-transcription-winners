"""Stage extra members/voters into a submission-assets folder on the volume, re-saved as fp16, with SHA-256 of every file.

Source: competition code, originally `src/tooling/stage_extra.py`; logic unchanged (comments scrubbed, paths adapted to this archive).

Stage extra held-out ensemble members/voters for packaging (CPU-only, on the ckpt volume):
copy each source dir into /ckpts/submission_assets/<tag>/<dst>, re-save CTC safetensors as
fp16 (asr.py loads every member in fp16 anyway -> identical inference, half the bytes), then
SHA-256 every staged file so the local download can be verified/repaired.

    modal run src/tooling/stage_extra.py --tag s10_extra \
        --items "m_p3m=hf_exports/20261001-073103_024fc7@avg,t_wc=runs/<run>/submission_assets/faster_whisper"
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

import pipeline_lib as lib

app = modal.App("nahuatl-stage-extra")
ckpt_vol = modal.Volume.from_name(lib.CKPT_VOLUME)
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.11.0", "safetensors", "numpy>=2.3,<2.5")
         .add_local_python_source("pipeline_lib"))


@app.function(image=image, cpu=4.0, memory=32768, timeout=3600, volumes={lib.CKPT_MOUNT: ckpt_vol})
def stage(tag: str, items: str) -> dict:
    import hashlib
    import shutil

    from safetensors.torch import load_file, save_file

    out = Path(lib.CKPT_MOUNT) / "submission_assets" / tag
    out.mkdir(parents=True, exist_ok=True)
    for spec in filter(None, items.split(",")):
        dst, src = spec.split("=", 1)
        d = out / dst
        if d.exists():
            shutil.rmtree(d)
        shutil.copytree(Path(lib.CKPT_MOUNT) / src, d)
        st = d / "model.safetensors"
        if st.exists():
            sd = load_file(str(st))
            save_file({k: (v.half() if v.is_floating_point() else v).contiguous() for k, v in sd.items()},
                      str(st), metadata={"format": "pt"})
        lib.log(f"[stage] {src} -> {d}")
    ckpt_vol.commit()
    hashes = {}
    for p in sorted(out.rglob("*")):
        if p.is_file():
            h = hashlib.sha256()
            with p.open("rb") as fh:
                for c in iter(lambda: fh.read(1 << 24), b""):
                    h.update(c)
            hashes[str(p.relative_to(out)).replace("\\", "/")] = [p.stat().st_size, h.hexdigest()]
    return hashes


@app.local_entrypoint()
def main(tag: str, items: str, out: str) -> None:
    res = stage.remote(tag, items)
    Path(out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"wrote {out}: {len(res)} files, {sum(v[0] for v in res.values()) / 1e9:.2f} GB")
