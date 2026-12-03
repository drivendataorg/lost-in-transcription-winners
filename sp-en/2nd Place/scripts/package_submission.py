#!/usr/bin/env python3
"""Build the competition submission archive (same layout as submission 3378).

    python scripts/package_submission.py --out submission/submission.zip

Layout of the archive (what the official runtime unzips into /code_execution/src/):
    main.py, postproc.py, rover.py, textnorm.py, sub_config.json     <- src/inference/
    models/<member>/... large weight files (stored, not compressed)   <- models/
    bundle.zip  = cn_fuse.py, parakeet_worker.py, omni_decoding.py, lit_audio.py,
                  the vendored `onnx_asr` package (not in the official runtime image)
                  and the small files of the model directories

The models are checked against the submission-3378 log first (scripts/verify_models.py).
The default original-3378 profile verifies all 41 full model hashes and reuses the exact original bundle
and 28-file layout, without installed vendor dependencies. Opt-in rebuilt-model packaging vendors
installed `onnx-asr==0.12.0` and supports explicitly rebuilt model manifests.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import io
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src/inference"
OUTER = ["main.py", "postproc.py", "rover.py", "textnorm.py", "sub_config.json"]
BUNDLED = ["cn_fuse.py", "parakeet_worker.py", "omni_decoding.py", "lit_audio.py"]
LARGE = {".bin", ".safetensors", ".onnx", ".data"}
MEMBERS = ["fw-large-v3-spen-v2b", "fw-large-v3-spen-s1", "fw-large-v3-spen-dev10", "fw-large-v3-turbo-spen-ft",
           "omni-ctc-1b-spen-oall", "parakeet-tdt-0.6b-v3-onnx", "qwen3-asr-1.7b"]


def write_file(archive, source, name, compression):
    # Avoid both tiny default writes and multi-MiB DrvFS allocation failures.
    info = zipfile.ZipInfo.from_file(source, name)
    info.compress_type = compression
    with source.open("rb") as src, archive.open(info, "w", force_zip64=True) as dst:
        shutil.copyfileobj(src, dst, length=512 * 1024)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "submission/submission.zip")
    from source_profiles import CHOICES
    ap.add_argument("--source-profile", choices=CHOICES, default="original-3378")
    ap.add_argument("--models-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--work-dir", type=Path, help="Linux filesystem staging directory recommended for WSL")
    ap.add_argument("--model-manifest", type=Path, help="full-hash manifest for explicitly rebuilt weights")
    return ap


def main() -> int:
    ap = build_parser()
    a = ap.parse_args()
    temporary = a.out.with_name(a.out.name + ".tmp")
    staged = (a.work_dir / (a.out.name + ".tmp")) if a.work_dir else temporary
    if a.out.exists() or temporary.exists():
        ap.error("output or temporary archive already exists")
    if staged != temporary and staged.exists():
        ap.error("staged archive already exists")

    if a.source_profile == "original-3378":
        if a.model_manifest:
            ap.error("original-3378 requires original weights; omit --model-manifest")
        from source_profiles import verify_original, original_sources, manifest, sha
        print(verify_original(a.models_dir), flush=True)
        src = original_sources()
        a.out.parent.mkdir(parents=True, exist_ok=True)
        staged.parent.mkdir(parents=True, exist_ok=True)
        entries = manifest()["outer"]
        with zipfile.ZipFile(staged, "x", allowZip64=True) as z:
            for name, rec in entries.items():
                f = (a.models_dir / name.removeprefix("models/")) if name.startswith("models/") else ((ROOT / "assets/original-3378/bundle.zip") if name == "bundle.zip" else src / name)
                if sha(f) != rec["sha256"]:
                    raise ValueError("original outer file mismatch: " + name)
                write_file(z, f, name, zipfile.ZIP_STORED if f.suffix in LARGE or name == "bundle.zip" else zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(staged) as z:
            if z.testzip():
                raise ValueError("archive CRC failure")
        if staged != temporary:
            with staged.open("rb") as source, temporary.open("xb") as target:
                shutil.copyfileobj(source, target, length=512 * 1024)
        temporary.rename(a.out)
        if staged != temporary:
            staged.unlink()
        print(f"wrote {a.out}; {len(entries)} exact original payloads; ZIP container metadata regenerated")
        return 0

    if a.model_manifest:
        from model_integrity import verify
        print(verify(a.models_dir, a.model_manifest), flush=True)
    else:
        rc = subprocess.run([sys.executable, str(ROOT / "scripts/verify_models.py"), "--models-dir", str(a.models_dir)]).returncode
        if rc:
            sys.exit("model verification failed; not packaging")

    outer = [(SRC / n, n) for n in OUTER]
    bundle = [(SRC / n, n) for n in BUNDLED]
    dist = importlib.metadata.distribution("onnx-asr")
    if dist.version != "0.12.0":
        ap.error("packaging requires onnx-asr==0.12.0")
    for rel in dist.files or []:
        name = str(rel).replace("\\", "/")
        if "__pycache__" in name or name.endswith(".pyc"):
            continue
        if name.startswith("onnx_asr/") or (name.startswith("onnx_asr-") and ".dist-info/" in name):
            bundle.append((Path(dist.locate_file(rel)), name))
    for m in MEMBERS:
        for f in sorted((a.models_dir / m).rglob("*")):
            if f.is_file() and not any(part.startswith(".") for part in f.relative_to(a.models_dir).parts):
                name = "models/" + f.relative_to(a.models_dir).as_posix()
                (outer if f.suffix in LARGE else bundle).append((f, name))

    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w", zipfile.ZIP_DEFLATED) as z:
        for f, n in bundle:
            write_file(z, f, n, zipfile.ZIP_DEFLATED)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    names = [n for _, n in outer + bundle]
    if len(names) != len(set(names)):
        ap.error("duplicate archive entries")
    staged.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(staged, "x", allowZip64=True) as z:
        for f, n in outer:
            write_file(z, f, n, zipfile.ZIP_STORED if f.suffix in LARGE else zipfile.ZIP_DEFLATED)
        z.writestr("bundle.zip", inner.getvalue(), compress_type=zipfile.ZIP_STORED)
    with zipfile.ZipFile(staged) as z:
        bad = z.testzip()
        if bad:
            sys.exit(f"archive CRC failed: {bad}")
    if staged != temporary:
        with staged.open("rb") as src, temporary.open("xb") as dst:
            shutil.copyfileobj(src, dst, length=128 * 1024)
    temporary.rename(a.out)
    if staged != temporary:
        staged.unlink()
    print(f"wrote {a.out} ({a.out.stat().st_size / 1e9:.1f} GB; {len(outer)} outer entries + bundle.zip with {len(bundle)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
