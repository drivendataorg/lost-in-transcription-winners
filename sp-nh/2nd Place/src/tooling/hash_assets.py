"""SHA-256 of every asset file on the Modal volume (the reference side of zip verification).

Source: competition code, originally `src/tooling/hash_assets.py`; logic unchanged (comments scrubbed, paths adapted to this archive).

SHA-256 of every file under /ckpts/submission_assets/<tag> (read-only), so a locally built
submission zip can be proven byte-identical to the assets that were validated on Modal.

    modal run src/tooling/hash_assets.py --tag final5 --out tmp/final5_hashes.json
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

import pipeline_lib as lib

app = modal.App("nahuatl-hash-assets")
ckpt_vol = modal.Volume.from_name(lib.CKPT_VOLUME)
image = modal.Image.debian_slim(python_version="3.12").add_local_python_source("pipeline_lib")


def _sha(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


@app.function(image=image, cpu=4.0, memory=8192, timeout=3600,
              volumes={lib.CKPT_MOUNT: ckpt_vol.read_only()})
def hash_tree(tag: str) -> dict:
    root = Path(f"{lib.CKPT_MOUNT}/submission_assets/{tag}")
    return {str(p.relative_to(root)).replace("\\", "/"): [p.stat().st_size, _sha(p)]
            for p in sorted(root.rglob("*")) if p.is_file()}


@app.local_entrypoint()
def main(tag: str, out: str) -> None:
    res = hash_tree.remote(tag)
    Path(out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"wrote {out}: {len(res)} files")
