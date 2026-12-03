"""Repair a local file in place from block hashes + patched blocks.

Source: competition code, originally `src/tooling/repair_file.py`; logic unchanged (comments scrubbed, paths adapted to this archive).

Repair ANY locally downloaded volume file that `modal volume get` silently corrupted:
compare per-4-MiB-block SHA-1 of the local copy with the volume original (CPU, read-only),
re-fetch only the differing blocks, patch in place, then verify the whole-file SHA-256.

    modal run src/tooling/repair_file.py --remote runs/<run>/submission_assets/faster_whisper/model.bin \
        --local tmp/wlv3/faster_whisper/model.bin
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import modal

import pipeline_lib as lib

app = modal.App("nahuatl-repair-file")
ckpt_vol = modal.Volume.from_name(lib.CKPT_VOLUME)
image = modal.Image.debian_slim(python_version="3.12").add_local_python_source("pipeline_lib")
BLOCK = 4 << 20


def _blocks(fh) -> list[str]:
    return [hashlib.sha1(c).hexdigest() for c in iter(lambda: fh.read(BLOCK), b"")]


@app.function(image=image, cpu=2.0, memory=4096, timeout=1800,
              volumes={lib.CKPT_MOUNT: ckpt_vol.read_only()})
def remote_blocks(remote: str) -> dict:
    p = Path(lib.CKPT_MOUNT) / remote
    with p.open("rb") as fh:
        blocks = _blocks(fh)
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for c in iter(lambda: fh.read(1 << 24), b""):
            h.update(c)
    return {"size": p.stat().st_size, "blocks": blocks, "sha256": h.hexdigest()}


@app.function(image=image, cpu=2.0, memory=8192, timeout=1800,
              volumes={lib.CKPT_MOUNT: ckpt_vol.read_only()})
def fetch_blocks(remote: str, idx: list[int]) -> dict:
    out = {}
    with (Path(lib.CKPT_MOUNT) / remote).open("rb") as fh:
        for i in idx:
            fh.seek(i * BLOCK)
            out[i] = fh.read(BLOCK)
    return out


@app.local_entrypoint()
def main(remote: str, local: str) -> None:
    ref = remote_blocks.remote(remote)
    lp = Path(local)
    if lp.stat().st_size != ref["size"]:
        raise SystemExit(f"size differs: local {lp.stat().st_size} vs volume {ref['size']}")
    with lp.open("rb") as fh:
        mine = _blocks(fh)
    bad = [i for i, (a, b) in enumerate(zip(ref["blocks"], mine)) if a != b]
    print(f"{lp.name}: {len(bad)} of {len(mine)} blocks differ {bad[:20]}")
    if bad:
        data = fetch_blocks.remote(remote, bad)
        with lp.open("r+b") as fh:
            for i in bad:
                fh.seek(i * BLOCK)
                fh.write(data[i])
    h = hashlib.sha256()
    with lp.open("rb") as fh:
        for c in iter(lambda: fh.read(1 << 24), b""):
            h.update(c)
    print("RESULT:", "IDENTICAL" if h.hexdigest() == ref["sha256"] else "STILL DIFFERENT")
