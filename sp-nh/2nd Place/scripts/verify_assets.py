"""Check that submission/ is byte-identical to the scored S11 bundle.

checksums/S11_SHA256SUMS.txt lists the SHA-256 of all 53 entries of the uploaded zip
(main.py, asr.py and 51 files under assets/). Large-file downloads can be silently corrupted
(we saw this during the competition), so run this after every download.

    python scripts/verify_assets.py                 # checks submission/
    python scripts/verify_assets.py --root <dir>    # checks another copy of the bundle
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT / "submission")
    parser.add_argument("--sums", type=Path, default=ROOT / "checksums" / "S11_SHA256SUMS.txt")
    args = parser.parse_args()

    expected = {}
    for line in args.sums.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, rel = line.split(None, 1)
            expected[rel.strip()] = digest
    bad = 0
    for rel, digest in sorted(expected.items()):
        path = args.root / rel
        if not path.is_file():
            print(f"MISSING   {rel}")
            bad += 1
            continue
        got = sha256(path)
        if got != digest:
            print(f"MISMATCH  {rel}")
            bad += 1
        else:
            print(f"ok        {rel}")
    print(f"\n{len(expected) - bad}/{len(expected)} files verified"
          + ("" if bad else " -> IDENTICAL to the scored S11 bundle"))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
