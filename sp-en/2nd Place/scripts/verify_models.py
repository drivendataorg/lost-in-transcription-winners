#!/usr/bin/env python3
"""Verify the model weights in models/ against submission 3378.

Two checks:
  1. The 37 SHA-256 prefixes printed by the official execution log of submission 3378
     (configs/model_hashes_3378.json). This supports correspondence; the original ZIP and its complete hashes are unavailable.
  2. The full SHA-256 of every file listed in models/SHA256SUMS (written by
     `scripts/verify_models.py --write-sums` from the verified local copy).

    python scripts/verify_models.py                 # check models/
    python scripts/verify_models.py --models-dir /path/to/models
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--write-sums", action="store_true", help="write models/SHA256SUMS after the prefix check passes")
    a = ap.parse_args()

    expected = json.loads((ROOT / "configs/model_hashes_3378.json").read_text(encoding="utf-8"))
    bad = 0
    full: dict[str, str] = {}
    for rec in expected:
        p = a.models_dir / rec["path"]
        if not p.is_file():
            print(f"MISSING   {rec['path']}")
            bad += 1
            continue
        h = sha256(p)
        full[rec["path"]] = h
        ok = h.startswith(rec["sha256_prefix"])
        bad += not ok
        print(f"{'OK' if ok else 'MISMATCH':9} {rec['path']}  {h[:12]} (log: {rec['sha256_prefix']})")
    print(f"\n{len(expected) - bad}/{len(expected)} files match the submission-3378 log")

    sums = a.models_dir / "SHA256SUMS"
    if sums.is_file() and not a.write_sums:
        for line in sums.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, rel = line.split(maxsplit=1)
            p = a.models_dir / rel.strip()
            h = full.get(rel.strip()) or (sha256(p) if p.is_file() else "")
            if h != digest:
                print(f"FULL-HASH MISMATCH {rel}")
                bad += 1
        print("full SHA-256 check against models/SHA256SUMS done")

    if a.write_sums and not bad:
        # Use verified paths, including model directories restored as symlinks.
        # Path.rglob on the root does not descend into those directory symlinks.
        lines = [f"{h}  {rel}" for rel, h in sorted(full.items())]
        sums.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"wrote {sums} ({len(lines)} files)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
