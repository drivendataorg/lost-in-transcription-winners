"""Build and validate the submission zip (main.py at root, every model/LM referenced by ensemble.json present, no junk).

Source: competition code, originally `build_zip.py`; logic unchanged (comments scrubbed, paths adapted to this archive).

Build and validate a submission zip for the Lost in Transcription Spanish-Nahuatl track.

Local-only glue. Zips a submission source folder, then re-opens the archive and checks the
things the platform actually validates — an earlier smoke test failed with "The submission
file your code generated is not a valid submission", so we verify aggressively rather than
spend a submission slot finding out.

During the competition this script had one target per submission (S01-S11), each
tied to its own source folder so every uploaded zip stayed paired with its platform
log. This copy keeps only the final one:

    python src/tooling/build_zip.py --target s11_real
    python src/tooling/build_zip.py --target s11_real --check-only

Checks:
  * `main.py` at the ZIP ROOT (the classic mistake is nesting it in a folder)
  * for `real`: asr.py + a complete CT2 model dir under assets/faster_whisper/
  * for `smoke`: warns if a model IS present (the probe is meant to be tiny)
  * no junk (__pycache__, .DS_Store, notebooks, logs, stale submission.csv)
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repo root
SUBMIT_FILES = ROOT / "submission"

# target -> (source folder, output zip name, expects a bundled model?)
# NOTE: each stem here is tied to ONE specific already-submitted (or about-to-be-submitted)
# zip per the submission-tracking convention ("the zip we sent" must stay paired with its log).
# Never repoint an EXISTING stem at a changed submission/ folder - add a NEW stem instead,
# or a past submission's on-disk artifact silently stops matching its own log.
TARGETS = {
    # The S11 submission folder in this repo. The weights, LMs and ensemble config live in
    # submission/assets/ (not published), so validation fails until they are restored there.
    "s11_real": (
        SUBMIT_FILES,
        "S11_REAL_omniasr-w2vbert-whisper4-mbr11.zip",
        True,
    ),
}

CT2_REQUIRED = ["model.bin", "config.json", "tokenizer.json"]
CT2_RECOMMENDED = ["preprocessor_config.json", "vocabulary.json", "vocabulary.txt"]

EXCLUDE_NAMES = {".DS_Store", "log.txt", "submission.csv"}
EXCLUDE_DIRS = {"__pycache__", ".ipynb_checkpoints", ".git"}
EXCLUDE_SUFFIXES = {".pyc", ".ipynb", ".log", ".zip"}


def _should_include(path: Path) -> bool:
    if path.name in EXCLUDE_NAMES or path.suffix in EXCLUDE_SUFFIXES:
        return False
    return not any(part in EXCLUDE_DIRS for part in path.parts)


def build(source: Path, zip_path: Path) -> Path:
    if not source.is_dir():
        raise SystemExit(f"missing source folder {source}")
    if not (source / "main.py").is_file():
        raise SystemExit(f"missing {source / 'main.py'} (required at zip root)")

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()

    files = sorted(p for p in source.rglob("*") if p.is_file() and _should_include(p))
    if not files:
        raise SystemExit("nothing to zip")

    print(f"zipping {len(files)} file(s)\n  from {source}\n  into {zip_path.name}")
    raw = 0
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            rel = path.relative_to(source)  # relative => main.py lands at the ROOT
            # multi-GB fp16 weights barely compress: store them (fast zip AND fast unzip
            # inside the 2 h runtime budget); text/ARPA files still get deflated
            big_binary = path.suffix in (".safetensors", ".bin", ".npy", ".pt")
            archive.write(path, arcname=str(rel).replace("\\", "/"),
                          compress_type=zipfile.ZIP_STORED if big_binary else zipfile.ZIP_DEFLATED)
            raw += path.stat().st_size
            if path.stat().st_size > 5e6:
                print(f"  + {rel}  ({path.stat().st_size / 1e6:.1f} MB)")
    size = zip_path.stat().st_size
    print(f"\nuncompressed {raw / 1e6:.1f} MB -> zip {size / 1e6:.1f} MB")
    return zip_path


def validate(zip_path: Path, expect_model: bool) -> bool:
    print(f"\n--- validating {zip_path.name} ---")
    ok = True
    with zipfile.ZipFile(zip_path) as archive:
        corrupt = archive.testzip()
        if corrupt is not None:
            print(f"  FAIL corrupt entry: {corrupt}")
            return False
        names = archive.namelist()
    print(f"  entries: {len(names)}")

    if "main.py" in names:
        print("  OK   main.py at zip root")
    else:
        nested = [n for n in names if n.endswith("/main.py")]
        print("  FAIL main.py NOT at zip root"
              + (f" (found nested: {nested[:3]})" if nested else ""))
        ok = False

    prefix = "assets/faster_whisper/"
    model_files = [n[len(prefix):] for n in names if n.startswith(prefix) and not n.endswith("/")]
    ctc_prefix = "assets/omniasr_ctc/"
    ctc_files = [n[len(ctc_prefix):] for n in names if n.startswith(ctc_prefix) and not n.endswith("/")]

    names_checked_hf = False
    if expect_model and "assets/ensemble.json" in names:
        import json as _json

        with zipfile.ZipFile(zip_path) as archive:
            cfg = _json.loads(archive.read("assets/ensemble.json"))
        print(f"  {'OK  ' if 'asr.py' in names else 'FAIL'} asr.py present")
        ok = ok and "asr.py" in names
        for m in cfg["members"]:
            base = f"assets/{m['dir']}/"
            required = ["config.json", "labels.json"]
            if m.get("kind") == "w2vbert":
                required.append("preprocessor_config.json")  # SeamlessM4TFeatureExtractor
            for req in required:
                present = base + req in names
                print(f"    {'OK  ' if present else 'FAIL'} {base}{req}")
                ok = ok and present
            # weights: single file, or shards listed by the HF index (3B export is sharded)
            if base + "model.safetensors" in names:
                print(f"    OK   {base}model.safetensors")
            elif base + "model.safetensors.index.json" in names:
                with zipfile.ZipFile(zip_path) as archive:
                    index = _json.loads(archive.read(base + "model.safetensors.index.json"))
                shards = sorted(set(index["weight_map"].values()))
                missing = [s for s in shards if base + s not in names]
                print(f"    {'OK  ' if not missing else 'FAIL'} {base} sharded weights "
                      f"{shards}" + (f" missing {missing}" if missing else ""))
                ok = ok and not missing
            else:
                print(f"    FAIL {base} no model weights")
                ok = False
        for tv in cfg.get("text_voters", []):  # faster-whisper CT2 dir
            for req in ("model.bin", "config.json", "tokenizer.json", "preprocessor_config.json"):
                present = f"assets/{tv['dir']}/{req}" in names
                print(f"    {'OK  ' if present else 'FAIL'} assets/{tv['dir']}/{req}")
                ok = ok and present
        lid_lms = set((cfg.get("text_lid") or {}).get("lms", {}).values())
        for lm in set(cfg["lm_by_variety"].values()) | lid_lms:
            present = f"assets/kenlm/{lm}" in names
            print(f"    {'OK  ' if present else 'FAIL'} assets/kenlm/{lm}")
            ok = ok and present
        print(f"    pivot={cfg['pivot']} members={[m['name'] for m in cfg['members']]} "
              f"keep_ids={len(cfg['keep_ids'])} combine={cfg.get('combine', 'rover')} "
              f"text_lid={'on' if lid_lms else 'off'} "
              f"text_voters={[tv['name'] for tv in cfg.get('text_voters', [])]}")
        expect_model = False
        names_checked_hf = True
    hf_prefix = "assets/ctc/"
    hf_files = [n[len(hf_prefix):] for n in names if n.startswith(hf_prefix) and not n.endswith("/")]
    if expect_model and hf_files:
        # HF CTC backend (asr_ctc_hf.py): no CT2 whisper model expected
        print(f"  {'OK  ' if 'asr.py' in names else 'FAIL'} asr.py present")
        ok = ok and "asr.py" in names
        for required in ("config.json", "model.safetensors", "labels.json"):
            present = required in hf_files
            print(f"    {'OK  ' if present else 'FAIL'} {hf_prefix}{required}")
            ok = ok and present
        lm_files = [n for n in names if n.startswith("assets/kenlm/") and not n.endswith("/")]
        if lm_files:
            import json as _json

            with zipfile.ZipFile(zip_path) as archive:
                cfg = _json.loads(archive.read("assets/kenlm/decode.json")) \
                    if "assets/kenlm/decode.json" in names else None
            if cfg is None:
                print("    FAIL assets/kenlm/ present but decode.json missing")
                ok = False
            else:
                wanted = set(cfg["lm_by_variety"].values())
                missing = [w for w in wanted if f"assets/kenlm/{w}" not in names]
                print(f"    {'OK  ' if not missing else 'FAIL'} kenlm LMs {sorted(wanted)}"
                      + (f" missing {missing}" if missing else ""))
                ok = ok and not missing
        else:
            print("    WARN no assets/kenlm -> greedy decoding (≈ +0.035 WER)")
        expect_model = False  # skip the whisper checks below
        names_checked_hf = True

    if expect_model:
        if "asr.py" in names:
            print("  OK   asr.py present")
        else:
            print("  WARN asr.py missing -> main.py falls back to empty transcripts")
        if not model_files:
            print(f"  FAIL no model at {prefix} -> would emit EMPTY transcripts (WER 1.0)")
            ok = False
        else:
            print(f"  OK   model dir {prefix} ({len(model_files)} files)")
            for required in CT2_REQUIRED:
                present = required in model_files
                print(f"    {'OK  ' if present else 'FAIL'} {required}")
                ok = ok and present
            extra = [f for f in CT2_RECOMMENDED if f in model_files]
            print(f"    ---- also present: {extra if extra else 'none'}")
        if ctc_files:
            has_onnx = any(f in ("model.int8.onnx", "model.onnx") for f in ctc_files)
            has_tokens = "tokens.txt" in ctc_files
            print(f"  OK   routing asset {ctc_prefix} ({len(ctc_files)} files) -> "
                  f"variety routing ACTIVE for nhw")
            print(f"    {'OK  ' if has_onnx else 'FAIL'} onnx model present")
            print(f"    {'OK  ' if has_tokens else 'FAIL'} tokens.txt present")
            ok = ok and has_onnx and has_tokens
    elif names_checked_hf:
        pass
    else:
        print(f"  OK   probe submission ({len(names)} entries, no model expected)")
        if model_files:
            print(f"  WARN {len(model_files)} model file(s) found — probe should be tiny")

        # A vendored-dependency probe legitimately carries a large `vendor/` tree (a
        # source-built fairseq2n and its pure-Python deps), so the "expected a few KB"
        # heuristic only applies to probes WITHOUT one.
        vendor_files = [n for n in names if n.startswith("vendor/") and not n.endswith("/")]
        if vendor_files:
            print(f"  OK   vendor/ tree present ({len(vendor_files)} files) -> dependency probe")
            checks = {
                "fairseq2n native ext": any(
                    "fairseq2n/bindings" in n and n.endswith(".so") for n in vendor_files
                ),
                "libfairseq2n.so": any(n.endswith("fairseq2n/lib/libfairseq2n.so") for n in vendor_files),
                "fairseq2 package": any(n.startswith("vendor/fairseq2/") for n in vendor_files),
                "omnilingual_asr": any(n.startswith("vendor/omnilingual_asr/") for n in vendor_files),
                "lang_ids.py": any(n.endswith("wav2vec2_llama/lang_ids.py") for n in vendor_files),
            }
            for label, present in checks.items():
                print(f"    {'OK  ' if present else 'FAIL'} {label}")
                ok = ok and present
            # Shipping our own torch/numpy would SHADOW the container's versions on sys.path
            # under a natively-built extension compiled against them - the most dangerous
            # possible mistake here, so fail loudly rather than warn.
            forbidden = sorted({
                n.split("/")[1] for n in vendor_files
                if n.split("/")[1].split(".")[0].split("-")[0]
                in {"torch", "numpy", "pandas", "nvidia", "triton", "torchaudio"}
            })
            if forbidden:
                print(f"    FAIL vendor/ ships runtime-provided packages: {forbidden[:6]}")
                ok = False
            else:
                print("    OK   no torch/numpy/pandas shadowing the container")
        elif zip_path.stat().st_size > 5e6:
            print(f"  WARN zip is {zip_path.stat().st_size / 1e6:.1f} MB — expected a few KB")

    junk = [
        n for n in names
        if "__pycache__" in n or n.endswith((".pyc", ".ipynb", ".log", "submission.csv"))
    ]
    print(f"  {'WARN junk: ' + str(junk[:5]) if junk else 'OK   no junk entries'}")

    print(f"\n  RESULT: {'PASS — safe to submit' if ok else 'FAIL — fix before submitting'}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=sorted(TARGETS), default="s11_real")
    parser.add_argument("--check-only", action="store_true", help="validate without rebuilding")
    args = parser.parse_args()

    source, zip_name, expect_model = TARGETS[args.target]
    zip_path = source.parent / zip_name

    if not args.check_only:
        build(source, zip_path)
    if not zip_path.exists():
        raise SystemExit(f"no zip at {zip_path}")
    return 0 if validate(zip_path, expect_model) else 1


if __name__ == "__main__":
    raise SystemExit(main())
