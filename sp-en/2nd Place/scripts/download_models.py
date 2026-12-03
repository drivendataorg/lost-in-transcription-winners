#!/usr/bin/env python3
"""Download every model needed for inference into models/ (about 20 GB).

  * Restore all seven original members from the supplied submission.zip with --weights-archive.
  * Alternatively, --weights-repo supplies fine-tuned members and the two zero-shot members
    are fetched publicly at fixed revisions matching the original model files.

    python scripts/download_models.py --weights-archive ../submission.zip --archive-sha256 <SHA256>

Requires `huggingface_hub` (included in requirements/inference-lock.txt).
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Restore fine-tuned weights from the supplied submission.zip.
# Supply --weights-repo when published, or place the original weights in models/.
WEIGHTS_REPO = None
FINE_TUNED = [
    "fw-large-v3-spen-v2b",
    "fw-large-v3-spen-s1",
    "fw-large-v3-spen-dev10",
    "fw-large-v3-turbo-spen-ft",
    "omni-ctc-1b-spen-oall",
]
PUBLIC = {
    # local dir: (repo id, revision)
    "qwen3-asr-1.7b": ("Qwen/Qwen3-ASR-1.7B", "7278e1e70fe206f11671096ffdd38061171dd6e5"),
    # All six files at this commit match the original full SHA-256 manifest.
    "parakeet-tdt-0.6b-v3-onnx": ("istupakov/parakeet-tdt-0.6b-v3-onnx", "8f23f0c03c8761650bdb5b40aaf3e40d2c15f1ce"),
}
PARAKEET_FILES = ["config.json", "decoder_joint-model.onnx", "encoder-model.onnx", "encoder-model.onnx.data", "vocab.txt",
                  "README.md"]


def main() -> int:

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--weights-repo", default=WEIGHTS_REPO)
    ap.add_argument("--weights-archive", type=Path, help="restore all seven models from the verified inference ZIP")
    ap.add_argument("--archive-sha256", help="expected full SHA-256 for --weights-archive")
    a = ap.parse_args()
    if a.weights_archive:
        from restore_submission_models import restore
        import json
        print(json.dumps(restore(a.weights_archive,a.models_dir,a.archive_sha256),indent=2))
        return 0
    from huggingface_hub import snapshot_download
    a.models_dir.mkdir(parents=True, exist_ok=True)

    if a.weights_repo:
        snapshot_download(a.weights_repo, local_dir=a.models_dir, allow_patterns=[f"{m}/*" for m in FINE_TUNED] + ["SHA256SUMS"])
    elif any(not (a.models_dir / m).is_dir() for m in FINE_TUNED):
        ap.error("fine-tuned weights missing: provide --weights-repo or restore the five original model directories")
    for local, (repo, rev) in PUBLIC.items():
        kw = {"allow_patterns": PARAKEET_FILES} if local.startswith("parakeet") else {}
        snapshot_download(repo, revision=rev, local_dir=a.models_dir / local, **kw)
    print(f"models downloaded to {a.models_dir}; now run: python scripts/verify_models.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
