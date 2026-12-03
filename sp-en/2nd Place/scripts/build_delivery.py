"""Create a curated source release; no local histories, credentials or datasets."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = "assemble_models.py Dockerfile.reference-runtime cudnn_reference_libraries.json check_cuda_libraries.py setup_inference.sh check_inference_result.py compare_omni_manifests.py compare_predictions.py download_models.py model_integrity.py package_submission.py prepare_data.sh prepare_dev_panel.py prepare_evaluation_panel.py prepare_smoke_manifests.py report_members.py resolve_whisper_base.py restore_submission_models.py run_inference.py run_official_wsl.sh source_profiles.py train_omni.sh train_whisper.sh validate_predictions.py verify_models.py build_delivery.py render_documentation.py".split()
DOCS = "solution-documentation.md public-profile.md reproduction-evidence.md external_data_and_models.md dev-member-metrics.md miami-member-metrics.md".split()
EVIDENCE = "clean-cuda-libraries.json clean-direct-dev155.metrics.json clean-direct-dev155.validation.json clean-official-dev155.metrics.json clean-official-dev155.validation.json clean-package-official-validation.json dev-preparation-validation.json manifests-comparison.json original-miami564.metrics.json reference-image-equivalence.json segments-comparison.json timing-and-experiments.json cleanup-validation.json".split()

def build(out):
    files = [ROOT / n for n in ("README.md", "LICENSE", "NOTICE", ".gitignore", ".gitattributes")]
    for directory in ("src", "configs", "requirements", "assets", "tests", "docs/third-party", "output/pdf"):
        files.extend(p for p in (ROOT / directory).rglob("*")
                     if "models" not in p.relative_to(ROOT).parts
                     and "__pycache__" not in p.parts and p.suffix != ".pyc" and p.is_file()
                     and not (p.is_relative_to(ROOT / "output/pdf") and p.suffix == ".png")
                     and p.relative_to(ROOT).as_posix() != "configs/historical-submission-3378.json"
                     and not (p.is_relative_to(ROOT / "src/training/historical") and p.suffix == ".py"))
    files.extend(ROOT / "scripts" / n for n in SCRIPTS)
    files.extend(ROOT / "docs" / n for n in DOCS)
    files.extend(ROOT / "docs/evidence" / n for n in EVIDENCE)
    files.extend(ROOT / "docs/figures" / n for n in ("ensemble.svg", "miami-wer.svg"))
    # Only the own source tree is included; no model links or historical training dumps.
    files = sorted(set(p for p in files if "models" not in p.relative_to(ROOT).parts and p.is_file()))
    if any(p.is_symlink() for p in files):
        raise ValueError("source release cannot depend on symbolic links")
    out.parent.mkdir(parents=True, exist_ok=True)
    index = {}
    with zipfile.ZipFile(out, "x", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            n = p.relative_to(ROOT).as_posix()
            data = p.read_bytes()
            if p.suffix in (".py", ".sh", ".json", ".md", ".txt", ".in"):
                import re
                if re.search(rb'(?:KGAT_|ak-|as-)[A-Za-z0-9_-]{16,}', data):
                    raise ValueError("possible credential in release: " + n)
            index[n] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
            z.writestr(n, data)
        z.writestr("SOURCE_MANIFEST.json", json.dumps(index, indent=2) + "\n")
    with zipfile.ZipFile(out) as z:
        if z.testzip():
            raise ValueError("source archive CRC failed")
    print(json.dumps({"archive": str(out), "files": len(index), "bytes": out.stat().st_size}, indent=2))

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    build(p.parse_args().out)
