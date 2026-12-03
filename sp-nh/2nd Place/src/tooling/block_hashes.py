"""Per-4-MiB block hashes of an asset, to locate corrupted blocks.

Source: competition code, originally `src/tooling/block_hashes.py`; logic unchanged (comments scrubbed, paths adapted to this archive).

Per-block SHA-1 (default 4 MiB blocks) of the omni member weight files in an asset tree,
to locate byte ranges where a locally downloaded copy differs from the volume original.

    modal run src/tooling/block_hashes.py --tag final4 --out tmp/final4_blocks.json
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

import pipeline_lib as lib

app = modal.App("nahuatl-block-hashes")
ckpt_vol = modal.Volume.from_name(lib.CKPT_VOLUME)
image = modal.Image.debian_slim(python_version="3.12").add_local_python_source("pipeline_lib")
BLOCK = 4 << 20


def blocks(path: Path) -> list[str]:
    import hashlib

    out = []
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(BLOCK), b""):
            out.append(hashlib.sha1(chunk).hexdigest()[:12])
    return out


@app.function(image=image, cpu=4.0, memory=8192, timeout=3600,
              volumes={lib.CKPT_MOUNT: ckpt_vol.read_only()})
def run(tag: str) -> dict:
    root = Path(f"{lib.CKPT_MOUNT}/submission_assets/{tag}")
    return {str(p.relative_to(root)).replace("\\", "/"): blocks(p)
            for p in sorted(root.glob("m_*/*.safetensors"))}


@app.local_entrypoint()
def main(tag: str, out: str) -> None:
    res = run.remote(tag)
    Path(out).write_text(json.dumps(res), encoding="utf-8")
    print(f"wrote {out}: " + ", ".join(f"{k}={len(v)}" for k, v in res.items()))
