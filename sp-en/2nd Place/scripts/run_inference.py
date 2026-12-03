#!/usr/bin/env python3
"""Run the full 7-model ensemble on a folder of audio, outside Docker.

    python scripts/run_inference.py --data-dir data/test --output submission/submission.csv

--data-dir must look like the competition test data: `test_metadata.csv` (or `submission_format.csv`) and `clips/`.
The default original-3378 profile uses the hash-verified original source and bundle.
Use the explicit rebuilt-model profile for models trained anew.
The recommended way to reproduce the leaderboard run is the official runtime container (see README, "Run inference").
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import shutil
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src/inference"


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", type=Path, required=True)
    from source_profiles import CHOICES
    ap.add_argument("--source-profile", choices=CHOICES, default="original-3378")
    ap.add_argument("--output", type=Path, default=ROOT / "submission/submission.csv")
    ap.add_argument("--models-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--model-manifest", type=Path, help="full-hash manifest for an explicitly rebuilt model set")
    ap.add_argument("--verify-only", action="store_true", help="check inputs/models without GPU inference")
    ap.add_argument("--dump-members", type=Path, help="record individual hypotheses for controlled comparisons")
    return ap


def main() -> int:
    ap = build_parser()
    a = ap.parse_args()

    cuda_validation = None
    if a.source_profile == "original-3378" and not a.verify_only:
        from check_cuda_libraries import verify as verify_cuda
        cuda_validation = verify_cuda()

    if not (a.data_dir / "clips").is_dir():
        sys.exit(f"{a.data_dir}/clips not found")
    metadata = a.data_dir / 'test_metadata.csv'
    if not metadata.exists(): metadata = a.data_dir / 'submission_format.csv'
    with metadata.open(encoding='utf-8-sig', newline='') as f:
        expected = [r['audio_filename'] for r in csv.DictReader(f)]
    if not expected or len(expected) != len(set(expected)):
        sys.exit('input IDs must be nonempty and unique')
    for name in expected:
        if Path(name).name != name or '\\' in name or not (a.data_dir / 'clips' / name).is_file():
            sys.exit('missing audio or unsafe input filename: ' + name)
    if a.output.exists():
        sys.exit(f"output already exists: {a.output}")
    src = SRC
    if a.source_profile == "original-3378":
        if a.model_manifest:
            ap.error("original-3378 requires original weights; omit --model-manifest")
        from source_profiles import original_sources, verify_original
        src = original_sources()
        model_validation = verify_original(a.models_dir)
    elif a.model_manifest:
        from model_integrity import verify
        model_validation = verify(a.models_dir, a.model_manifest)
    else:
        if subprocess.run([sys.executable, str(ROOT / "scripts/verify_models.py"), "--models-dir", str(a.models_dir)]).returncode:
            sys.exit("model verification failed")
        model_validation = {"mode": "historical_prefixes", "files": 37}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    if a.verify_only:
        report = a.output.with_suffix(".verification.json")
        report.write_text(json.dumps({"source_profile": a.source_profile, "model_validation": model_validation, "gpu_inference_executed": False}, indent=2) + "\n", encoding="utf8")
        print(report)
        return 0
    stage = a.output.parent / (a.output.stem + ".source")
    if stage.exists(): sys.exit("inference source staging directory exists: " + str(stage))
    stage.mkdir()
    code_hashes = {}
    for name in ("main.py", "postproc.py", "rover.py", "textnorm.py", "sub_config.json", "cn_fuse.py", "parakeet_worker.py", "omni_decoding.py", "lit_audio.py"):
        shutil.copy2(src / name, stage / name)
        code_hashes[name] = hashlib.sha256((src / name).read_bytes()).hexdigest()
    if a.source_profile == "original-3378":
        from source_profiles import stage_original_vendor
        stage_original_vendor(stage)
    (stage / "models").symlink_to(a.models_dir.resolve(), target_is_directory=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, LIT_DATA_DIR=str(a.data_dir.resolve()), LIT_SUBMISSION_PATH=str(a.output.resolve()),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    env.pop("LIT_FORCE_FALLBACK", None)
    if a.dump_members:
        if a.dump_members.exists(): sys.exit("member dump output exists")
        a.dump_members.parent.mkdir(parents=True, exist_ok=True)
        env["LIT_DUMP_MEMBERS"] = str(a.dump_members.resolve())
    log_path = a.output.with_suffix(".log.txt")
    with log_path.open("x", encoding="utf8") as log:
        with subprocess.Popen([sys.executable, "-u", str((stage / "main.py").resolve())], env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              encoding="utf8", errors="replace", bufsize=1) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            rc = process.wait()
    report = a.output.with_suffix('.validation.json')
    check = subprocess.run([sys.executable, str(ROOT/'scripts/check_inference_result.py'),
        '--data', str(a.data_dir), '--log', str(log_path), '--predictions', str(a.output), '--report', str(report)])
    result = json.loads(report.read_text(encoding='utf8'))
    complete = rc == 0 and check.returncode == 0
    result.update(complete_fusion=complete, return_code=rc, model_validation=model_validation, source_profile=a.source_profile,
                  cuda_library_validation=cuda_validation,
                  inference_code_sha256=code_hashes)
    report.write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
    if not complete:
        sys.exit("inference incomplete or degraded; inspect " + str(log_path))
    print(f"exit code {rc}; predictions: {a.output}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
