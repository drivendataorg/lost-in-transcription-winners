"""Serve the exact bytes of selected 4 MiB blocks for targeted repair.

Source: competition code, originally `src/tooling/patch_blocks.py`; logic unchanged (comments scrubbed, paths adapted to this archive).

Repair locally downloaded member weights by fetching only the corrupted 4 MiB blocks from the
volume original (read-only), and report which tensors those byte ranges belong to.

    modal run src/tooling/patch_blocks.py --tag final5 --blocks-json tmp/bad_blocks.json \
        --out tmp/patch_payload.npz
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

import pipeline_lib as lib

app = modal.App("nahuatl-patch-blocks")
ckpt_vol = modal.Volume.from_name(lib.CKPT_VOLUME)
image = (modal.Image.debian_slim(python_version="3.12").pip_install("numpy>=2.3,<2.5")
         .add_local_python_source("pipeline_lib"))
BLOCK = 4 << 20


@app.function(image=image, cpu=2.0, memory=8192, timeout=1800,
              volumes={lib.CKPT_MOUNT: ckpt_vol.read_only()})
def fetch(tag: str, bad: dict) -> dict:
    import struct

    root = Path(f"{lib.CKPT_MOUNT}/submission_assets/{tag}")
    out = {}
    for rel, idxs in bad.items():
        path = root / rel
        with path.open("rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(n))
            base = 8 + n
            spans = sorted((base + v["data_offsets"][0], base + v["data_offsets"][1], k, v["dtype"],
                            v["shape"]) for k, v in header.items() if k != "__metadata__")
            blocks, tensors = {}, {}
            for i in idxs:
                fh.seek(i * BLOCK)
                blocks[str(i)] = fh.read(BLOCK)
                lo, hi = i * BLOCK, (i + 1) * BLOCK
                tensors[str(i)] = [f"{k} {dt}{shape} [{max(lo, a) - a}:{min(hi, b) - a} of {b - a} B]"
                                   for a, b, k, dt, shape in spans if a < hi and b > lo] or \
                                  (["<header>"] if lo < base else [])
        out[rel] = {"blocks": blocks, "tensors": tensors}
    return out


@app.local_entrypoint()
def main(tag: str, blocks_json: str, out: str) -> None:
    bad = json.loads(Path(blocks_json).read_text())
    res = fetch.remote(tag, bad)
    import pickle

    Path(out).write_bytes(pickle.dumps(res))
    for rel, r in res.items():
        print(rel)
        for i, ts in r["tensors"].items():
            print(f"  block {i}: " + " | ".join(ts))
