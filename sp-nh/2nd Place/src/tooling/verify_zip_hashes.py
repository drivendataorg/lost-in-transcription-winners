"""Verify every entry of a built zip against the volume's SHA-256 list (IDENTICAL or fail).

Source: competition code, originally `src/tooling/verify_zip_hashes.py`; logic unchanged (comments scrubbed, paths adapted to this archive).

Prove a built submission zip is byte-identical to what was validated:
  * assets/m_*/ and assets/kenlm/ entries vs the Modal asset tree hashes
    (src/tooling/hash_assets.py output, e.g. final5)
  * asr.py / main.py / assets/ensemble.json vs the local source folder
Entries present on only one side are listed too.

    python src/tooling/verify_zip_hashes.py ZIP SOURCE_DIR VOLUME_HASHES.json
"""

from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path


def sha_stream(fh) -> str:
    h = hashlib.sha256()
    for block in iter(lambda: fh.read(1 << 24), b""):
        h.update(block)
    return h.hexdigest()


def main() -> None:
    zpath, src, vol_json = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    vol = {}
    for extra in sys.argv[3:]:  # several hash files may be merged (e.g. final5 + val5 t_wlv3)
        vol.update(json.loads(Path(extra).read_text(encoding="utf-8")))
    ok = True
    with zipfile.ZipFile(zpath) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        for n in names:
            with z.open(n) as fh:
                digest = sha_stream(fh)
            size = z.getinfo(n).file_size
            if n.startswith(("assets/m_", "assets/t_", "assets/kenlm/")):
                key = n[len("assets/"):]
                ref = vol.get(key)
                if ref is None:
                    status = "NOT ON VOLUME"
                    ok = False
                elif ref[1] != digest:
                    status = f"MISMATCH (vol {ref[0]} B)"
                    ok = False
                else:
                    status = "ok = volume"
            else:
                local = src / n
                if not local.exists():
                    status, ok = "NOT IN SOURCE", False
                else:
                    with local.open("rb") as fh:
                        same = sha_stream(fh) == digest
                    status = "ok = source" if same else "MISMATCH vs source"
                    ok = ok and same
            print(f"  {status:22s} {size:>12,d}  {n}")
        zip_keys = {n[len('assets/'):] for n in names if n.startswith("assets/")}
        for key in sorted(vol):
            if key.startswith(("m_", "t_", "kenlm/")) and key not in zip_keys \
                    and not key.endswith("lm_report.json"):
                print(f"  {'ON VOLUME, NOT IN ZIP':22s} {vol[key][0]:>12,d}  assets/{key}")
    print("RESULT:", "IDENTICAL" if ok else "DIFFERENCES FOUND")


if __name__ == "__main__":
    main()
