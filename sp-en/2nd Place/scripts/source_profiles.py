"""Explicit provenance for original submission 3378 inference."""
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHOICES = ("reconstructed", "original-3378")

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def manifest():
    return json.loads((ROOT / "configs/original_3378_files.json").read_text())

def original_sources():
    src = ROOT / "src/historical_inference_3378"
    m = manifest()
    for name, rec in m["sources"].items():
        if sha(src / name) != rec["sha256"]:
            raise ValueError("original source hash mismatch: " + name)
    bundle = ROOT / "assets/original-3378/bundle.zip"
    if sha(bundle) != m["outer"]["bundle.zip"]["sha256"]:
        raise ValueError("original bundle hash mismatch")
    return src

def verify_original(models):
    original_sources()
    m = manifest()
    members = {Path(n).parts[0] for n in m["models"]}
    actual = {p.relative_to(models).as_posix() for member in members
              for p in (models / member).rglob("*") if p.is_file()
              and "__pycache__" not in p.parts and not p.name.startswith(".")}
    if actual != set(m["models"]):
        raise ValueError("original model inventory mismatch")
    for name, rec in m["models"].items():
        if sha(models / name) != rec["sha256"]:
            raise ValueError("original model hash mismatch: " + name)
    return {"mode": "original_full_sha256", "files": len(actual)}

def stage_original_vendor(stage):
    # The original bundle also contains models. Never write through model links.
    with zipfile.ZipFile(ROOT / "assets/original-3378/bundle.zip") as z:
        for name in z.namelist():
            parts = Path(name).parts
            if name.startswith(("onnx_asr/", "onnx_asr-")):
                if ".." in parts or Path(name).is_absolute() or "\\" in name:
                    raise ValueError("unsafe vendor path")
                z.extract(name, stage)
