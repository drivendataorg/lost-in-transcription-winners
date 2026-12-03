"""Download the S11 model assets from Hugging Face into submission/assets/ and verify them.

The assets folder is exactly the `assets/` directory of the scored submission zip (7 CTC
models, 4 CTranslate2 Whisper models, 4 KenLM ARPA files, ensemble.json; ~20.8 GB). After this
script, `submission/` is byte-for-byte the S11 submission (checked against
checksums/S11_SHA256SUMS.txt).

    pip install "huggingface_hub==0.36.2"
    export HF_TOKEN=<read token from the author>   # the repository is private
    python scripts/download_weights.py              # default repo: sidchow04/mdc-lit-nahuatl-s11
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = os.environ.get("LIT_WEIGHTS_REPO", "sidchow04/mdc-lit-nahuatl-s11")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-id", default=DEFAULT_REPO,
                        help="Hugging Face model repository holding assets/ (or set LIT_WEIGHTS_REPO)")
    parser.add_argument("--revision", default=None, help="optional commit/tag to pin")
    parser.add_argument("--dest", type=Path, default=ROOT / "submission",
                        help="folder that receives assets/ (default: submission/)")
    parser.add_argument("--skip-verify", action="store_true")
    args = parser.parse_args()
    if not args.repo_id:
        parser.error("pass --repo-id (see README.md, 'Model weights')")

    from huggingface_hub import snapshot_download

    path = snapshot_download(
        repo_id=args.repo_id,
        repo_type="model",
        revision=args.revision,
        local_dir=str(args.dest),
        allow_patterns=["assets/*", "assets/**/*"],
        max_workers=8,
    )
    print(f"downloaded to {path}")
    # huggingface_hub keeps download metadata in <local_dir>/.cache/; remove it so
    # submission/ holds exactly the bundle (build_zip.py would otherwise zip it too)
    shutil.rmtree(args.dest / ".cache", ignore_errors=True)
    if args.skip_verify:
        return 0
    return subprocess.call([sys.executable, str(ROOT / "scripts" / "verify_assets.py"),
                            "--root", str(args.dest)])


if __name__ == "__main__":
    raise SystemExit(main())
