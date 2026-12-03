"""Run the unmodified S11 submission (submission/main.py + asr.py) outside Docker.

    python scripts/run_inference.py --data-dir data/data --out-dir outputs
    python scripts/run_inference.py --data-dir work/data --out-dir outputs --no-time-limits

--data-dir must contain clips/ and test_metadata.csv (the platform layout; make one for any
audio folder with scripts/make_manifest.py). The prediction file is <out-dir>/submission.csv
with columns audio_filename,transcript.

Default = exactly the platform behaviour: main.py stops after 6,600 s and writes fallback
transcripts for any clips left, and the three optional Whisper voters (wc, w1, wb) are
skipped once transcription has run for 4,500 s. On the platform A100 the 1,235 test clips
took 3,951 s, so neither guard fired. On slower hardware or a larger input, pass
--no-time-limits: it lifts the 6,600 s budget and points the code at a view of the assets
whose ensemble.json has no voter cutoff (every other file is a symlink to submission/assets/,
nothing is modified in place).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUBMISSION = ROOT / "submission"


def unlimited_assets_view(src: Path, dst: Path) -> Path:
    """Mirror src/ into dst/ with symlinks, rewriting only ensemble.json."""
    for path in sorted(src.rglob("*")):
        rel = path.relative_to(src)
        target = dst / rel
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            target.unlink()
        if rel.as_posix() == "ensemble.json":
            cfg = json.loads(path.read_text(encoding="utf-8"))
            cfg["optional_voter_cutoff_s"] = 1e12
            target.write_text(json.dumps(cfg, indent=1, ensure_ascii=False), encoding="utf-8")
        else:
            try:
                os.symlink(path.resolve(), target)
            except OSError:
                os.link(path.resolve(), target)  # e.g. Windows without symlink rights
    return dst


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="folder with clips/ and test_metadata.csv")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs",
                        help="where submission.csv is written [default: outputs/]")
    parser.add_argument("--no-time-limits", action="store_true",
                        help="lift the 6,600 s budget and the 4,500 s optional-voter cutoff")
    args = parser.parse_args()

    assets = SUBMISSION / "assets"
    if not (assets / "ensemble.json").is_file() or not (assets / "m_3b").is_dir():
        raise SystemExit("submission/assets/ is incomplete: run scripts/download_weights.py first")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update({
        "LIT_ROOT": str(args.out_dir.resolve()),
        "LIT_DATA_DIR": str(args.data_dir.resolve()),
        "LIT_SUBMISSION_DIR": str(args.out_dir.resolve()),
        "PYTHONUNBUFFERED": "1",
    })
    if args.no_time_limits:
        env["LIT_TIME_BUDGET_SECONDS"] = "1e12"
        env["LIT_ASSETS"] = str(unlimited_assets_view(assets, args.out_dir / "_assets_unlimited"))
    code = subprocess.call([sys.executable, str(SUBMISSION / "main.py")], env=env,
                           cwd=str(SUBMISSION))
    print(f"exit {code}; predictions: {args.out_dir / 'submission.csv'}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
