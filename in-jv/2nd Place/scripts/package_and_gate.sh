#!/bin/bash
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
#
# package_and_gate.sh: build a submission zip and smoke-test it before upload.
#
# On our machines the Python interpreters, the development-set folder and the temporary folder were fixed
# paths inside this script; this copy reads them from the environment (see the optional variables below).
# The md5 that pipelines/arm_E/package_E.sh checks is that of the copy on our machines.
#
# How to run it (needs zip and unzip):
#   scripts/package_and_gate.sh <src_dir> <cs_model_dir> <ind_model_dir|none> <out_zip> <track>
#
#   src_dir        inference code; its *.py files and sub-folders go into the zip (here: submission_src)
#   cs_model_dir   the fine-tuned model ("cs" = code-switched speech), here the averaged model written by
#                  weight_soup.py; becomes model/ in the zip
#   ind_model_dir  the second model, used for clips tagged as Indonesian ("ind"); becomes model_ind/ in
#                  the zip. Pass "none" to leave it out.
#   out_zip        the zip to write
#   track          injv for this submission (Indonesian-Javanese). spen and nahuatl are accepted too; their
#                  fixture clips come from fixed folders under $HOME.
#
#   Relative paths are resolved against the working directory. The README's command is run from the folder
#   that holds scripts/ and submission_src/.
#
# What it does:
#   1. Checks the package versions of the "parity" Python environment, one that mirrors the official
#      runtime (only when PAR is set).
#   2. Collects the inference code and the model folders in a temporary staging folder.
#   3. Zips that folder, with main.py at the root of the zip.
#   4. Builds a test fixture: 12 development clips plus the two input files that main.py reads.
#   5. Runs main.py from the unpacked zip on that fixture.
#   6. Checks the log and the output file of that run.
#   7. Prints the zip's sha256, removes the temporary folders, and exits 0 on PASS or 1 on FAIL.
#   Steps 4 to 6 are the smoke test that the messages call the "D19 gate"; a zip has to pass it before
#   it is uploaded.
#
# Optional environment variables:
#   PY           python of the training environment (default: python3 on PATH). It builds the fixture and
#                evaluates the run, so it needs the soundfile package.
#   PAR          python of a "parity" environment that mirrors the official runtime (tensorflow 2.21,
#                keras 3, transformers 4.57.6, torch 2.11.0, qwen-asr 0.0.6). The zip is run with it.
#                Default: $PY, and step 1 is skipped.
#   LIT_DEV_DIR  development-set folder with metadata.tsv and clips/
#                (default: $HOME/data/indonesian_dev/indonesian_dev)
#   TMPDIR       where the staging and fixture folders are created (default: /tmp)
#   GATE_ONLY    1 = if <out_zip> already exists, test it as it is instead of rebuilding it (steps 1 and 2
#                still run)
#   OMNI_DIR     an extra model folder to include in the zip as omni/
#
# What it writes:
#   <out_zip>, and when the gate fails a copy of the run log (<out_zip without .zip>.gatefail.log).
#   It prints sizes, one PASS/FAIL line per check, the gate result and the zip's sha256. If the run leaves
#   no output file, it also prints the last 25 lines of the run log.

# Stop if a variable is unset, for example when an argument is missing.
set -u

SRC=$1
CS=$2
IND=$3
OUT=$4
TRACK=$5

# Choose the Python interpreters. With PAR set, step 1 runs. Without it, PAR falls back to $PY and step 1
# is skipped.
PY=${PY:-$(command -v python3)}
if [ -n "${PAR:-}" ]; then CHECK_PINS=1; else PAR=$PY; CHECK_PINS=0; fi

# Exported because the fixture builder in step 4 reads it from the environment.
export LIT_DEV_DIR=${LIT_DEV_DIR:-$HOME/data/indonesian_dev/indonesian_dev}

# ---- 1. Check the parity environment ----
# The Python lines below run in the parity environment. They compare the installed versions of five
# packages with the expected version prefixes and print "pins: PASS" or "pins: FAIL". If the check does
# not pass, the script stops here.
echo "=== parity venv pins ==="
if [ "$CHECK_PINS" = 0 ]; then echo "pins: SKIPPED (no PAR parity venv given)"; else
  $PAR - <<'PYEOF' || { echo "PARITY PINS FAIL"; exit 1; }
import importlib.metadata as md, sys
req={"tensorflow":"2.21","keras":"3.","transformers":"4.57.6","torch":"2.11.0","qwen-asr":"0.0.6"}
ok=all(md.version(p).startswith(v) for p,v in req.items()); print("pins:", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
PYEOF
fi

# ---- 2. Stage the payload ----
# Everything that goes into the zip is first collected in a fresh temporary folder.
STAGE=$(mktemp -d "${TMPDIR:-/tmp}/pkg.XXXX") || {
  echo "mktemp failed"
  exit 1
}
[ -n "$STAGE" ] && [ -d "$STAGE" ] || {
  echo "STAGING FAIL: no stage dir"
  exit 1
}

# Inference code: the *.py files of <src_dir> plus its sub-folders (vendored packages or assets), without
# Python cache folders.
cp "$SRC"/*.py "$STAGE"/
for d in "$SRC"/*/; do [ "$(basename "$d")" = "__pycache__" ] || cp -r "$d" "$STAGE"/; done
find "$STAGE" -name "__pycache__" -type d -prune -exec rm -rf {} + 2>/dev/null

# *.txt files are copied for the nahuatl track only (its bundle carries a Spanish lexicon).
if [ "$TRACK" = nahuatl ]; then cp "$SRC"/*.txt "$STAGE"/ 2>/dev/null || true; fi

# Models: <cs_model_dir> becomes model/, and <ind_model_dir> becomes model_ind/ unless it is "none".
cp -r "$CS" "$STAGE/model"
if [ "$IND" != none ]; then cp -r "$IND" "$STAGE/model_ind"; fi

# Optional extra model folder (OMNI_DIR): added as omni/, hard-linked when possible and copied otherwise.
if [ -n "${OMNI_DIR:-}" ]; then
  echo "including Omnilingual dir $OMNI_DIR"
  cp -rl "$OMNI_DIR" "$STAGE/omni" 2>/dev/null || cp -r "$OMNI_DIR" "$STAGE/omni"
fi

# Make sure the model folders and main.py really arrived. Without model/ in the zip (and with no LIT_MODEL
# override), main.py falls back to the hub model id openai/whisper-large-v3, so a missing folder is caught
# here (and again by the gate).
[ -f "$STAGE/model/config.json" ] || {
  echo "STAGING FAIL: no model/config.json"
  exit 1
}
if [ "$IND" != none ]; then
  [ -f "$STAGE/model_ind/config.json" ] || {
    echo "STAGING FAIL: no model_ind/config.json"
    exit 1
  }
fi
[ -f "$STAGE/main.py" ] || {
  echo "STAGING FAIL: no main.py"
  exit 1
}

# Report the size of the staging folder and of each model folder.
echo "staged: $(du -sh "$STAGE" | cut -f1), model=$(du -sh "$STAGE/model" | cut -f1)$(
  [ "$IND" != none ] && echo ", model_ind=$(du -sh "$STAGE/model_ind" | cut -f1)"
)"

# ---- 3. Build the zip ----
# zip runs from inside the staging folder, so main.py sits at the root of the archive. With GATE_ONLY=1 and
# an existing zip, that file is left untouched (its sha256 stays the same) and only tested.
if [ "${GATE_ONLY:-}" = 1 ] && [ -s "$OUT" ]; then
  echo "GATE_ONLY: using existing $OUT ($(stat -c %s "$OUT") bytes) -- sha is preserved"
else
  rm -f "$OUT"
  OUTABS=$(realpath -m "$OUT")
  (cd "$STAGE" && zip -qr "$OUTABS" .) &&
    echo "zip: $OUT ($(stat -c %s "$OUT") bytes, $(unzip -l "$OUT" | tail -1 | awk '{print $2}') files)"
fi

# ---- 4. Build the 12-clip test fixture ----
# A second temporary folder holds the test: bundle/ is the unpacked zip, data/ the input, out/ the result.
FX=$(mktemp -d "${TMPDIR:-/tmp}/fx.XXXX") || {
  echo "mktemp failed"
  exit 1
}
mkdir -p "$FX/data/clips" "$FX/out" "$FX/bundle"
unzip -qq "$OUT" -d "$FX/bundle"

# The Python lines below draw 12 clips from the development set (random seed 19, so the same metadata.tsv
# always gives the same 12) and copy them to data/clips/. Next to them they write main.py's two input files:
#   test_metadata.csv      audio_filename, file_duration_seconds (read from the audio file, rounded to whole
#                          seconds) and language
#   submission_format.csv  audio_filename and an empty transcript
# The development set is $LIT_DEV_DIR for injv. spen and every other track value read a fixed folder
# under $HOME.
$PY - "$TRACK" "$FX/data" <<'PYEOF'
import csv, random, shutil, sys, soundfile as sf
from pathlib import Path
track, out = sys.argv[1], Path(sys.argv[2])
if track == "injv":
    import os; src = Path(os.environ["LIT_DEV_DIR"]); rows=list(csv.DictReader(open(src/"metadata.tsv"),delimiter="\t")); lang=lambda r:r["language"]
elif track == "spen":
    src = Path.home()/"opendata/spen/dev/enspa_dev"; rows=list(csv.DictReader(open(src/"metadata.tsv"),delimiter="\t")); lang=lambda r:r["language"]
else:
    src = Path.home()/"data/nahuatl_dev/nahuatl_dev"; rows=list(csv.DictReader(open(src/"metadata.tsv"),delimiter="\t")); lang=lambda r:r["language"]
random.seed(19); pick=random.sample(rows,12); meta=[]; fmt=[]
for r in pick:
    fn=r["audio_filename"]; s=src/"clips"/fn; shutil.copy(s,out/"clips"/fn)
    meta.append({"audio_filename":fn,"file_duration_seconds":int(round(sf.info(str(s)).duration)),"language":lang(r)}); fmt.append({"audio_filename":fn,"transcript":""})
csv.DictWriter(open(out/"test_metadata.csv","w",newline=""),fieldnames=["audio_filename","file_duration_seconds","language"]).writeheader()
with open(out/"test_metadata.csv","a",newline="") as f: csv.DictWriter(f,fieldnames=["audio_filename","file_duration_seconds","language"]).writerows(meta)
with open(out/"submission_format.csv","w",newline="") as f: w=csv.DictWriter(f,fieldnames=["audio_filename","transcript"]); w.writeheader(); w.writerows(fmt)
print("fixture: 12 clips")
PYEOF

# ---- 5. Run the zip on the fixture ----
# main.py from the unpacked zip is started in the fixture folder with $PAR. LIT_DATA_DIR and
# LIT_SUBMISSION_PATH point it at the fixture's input and output, and timeout ends the run after 30 minutes.
# Everything it prints goes to gate.log; only its exit status is shown here.
echo "=== gate run (parity venv) ==="
(
  cd "$FX" &&
    LIT_DATA_DIR="$FX/data" LIT_SUBMISSION_PATH="$FX/out/submission.csv" timeout 1800 $PAR bundle/main.py > gate.log 2>&1
  echo "exit=$?"
)

# No output file, or an empty one: show the end of the log, keep a copy of the log next to the zip, print
# the zip's sha256, clean up and stop.
if [ ! -s "$FX/out/submission.csv" ]; then
  echo "GATE RUN PRODUCED NO SUBMISSION -- last 25 log lines:"
  tail -25 "$FX/gate.log"
  cp "$FX/gate.log" "${OUT%.zip}.gatefail.log"
  echo "full log: ${OUT%.zip}.gatefail.log"
  echo "D19 GATE: FAIL (no output)"
  echo "sha256: $(sha256sum "$OUT" | cut -c1-64)"
  rm -rf "$STAGE" "$FX"
  exit 1
fi

# ---- 6. Check the run ----
# The Python lines below read gate.log and out/submission.csv, print one PASS/FAIL line per check and then
# "D19 GATE: PASS" if every check holds (otherwise FAIL), followed by the number of checks that passed. The
# checks, by the label they print:
#   ENGINE banner               the engine announced itself in the log ("ENGINE=...")
#   no silent ensemble          that engine is not the multi-model ensemble (MBREnsembleEngine)
#   model resolved FROM BUNDLE  the engine line shows a model path inside the unpacked zip (bundle/model)
#   no hub fallback             the last "Loading model:" line, if there is one, does not name the hub model
#                               openai/whisper-large-v3
#   no traceback                the log holds no Python traceback
#   model_ind resolved          model_ind appears in the log (only checked when a second model was given)
#   12 rows                     submission.csv has 12 rows
#   12/12 non-empty             12 of them have a transcript that is not blank
#   header                      the header of submission.csv is audio_filename,transcript
#   wall clock >=10s (...)      the log reports "Wrote 12 predictions in <N>s" with N of at least 10
#                               (at least 1 for a CTC engine)
# After the checks they repeat the log lines that start with "[" and contain "NORMALISER"
# or "ENGINE=" (the first 150 characters of each). tee keeps a copy of this report in gate_result.txt.
$PY - "$FX" "$IND" <<'PYEOF' | tee "$FX/gate_result.txt"
import csv, re, sys
fx, ind = sys.argv[1], sys.argv[2]; log=open(f"{fx}/gate.log",errors="replace").read()
C=[("ENGINE banner", "ENGINE=" in log), ("no silent ensemble", "ENGINE=MBREnsembleEngine" not in log),
   ("model resolved FROM BUNDLE", re.search(r"ENGINE=\w+ .*bundle/model", log) is not None),
   ("no hub fallback", "openai/whisper-large-v3" not in log.split("Loading model:")[-1].split("\n")[0] if "Loading model:" in log else True),
   ("no traceback", "Traceback" not in log)]
if ind != "none": C.append(("model_ind resolved", "model_ind" in log))
rows=list(csv.DictReader(open(f"{fx}/out/submission.csv"))); ne=sum(1 for r in rows if (r["transcript"] or "").strip())
C+= [("12 rows", len(rows)==12), ("12/12 non-empty", ne==12), ("header", list(rows[0].keys())==["audio_filename","transcript"] if rows else False)]
m=re.search(r"Wrote 12 predictions in (\d+)s", log); C.append(("wall clock >=10s (>=1s for CTC engines, D185)", bool(m and (int(m.group(1))>=10 or ("ENGINE=CtcEngine" in log and int(m.group(1))>=1)))))
for n,ok in C: print(f"  {'PASS' if ok else 'FAIL'}  {n}")
print(f"D19 GATE: {'PASS' if all(ok for _,ok in C) else 'FAIL'} ({sum(ok for _,ok in C)}/{len(C)})")
for line in log.splitlines():
    if line.startswith("[") and ("NORMALISER" in line or "ENGINE=" in line): print("   ", line[:150])
PYEOF

# ---- 7. Report and clean up ----
# Print the zip's sha256. On PASS, remove the temporary folders and exit 0. Otherwise keep a copy of the run
# log next to the zip, remove the temporary folders and exit 1.
echo "sha256: $(sha256sum "$OUT" | cut -c1-64)"
if grep -q "D19 GATE: PASS" "$FX/gate_result.txt" 2>/dev/null; then
  rm -rf "$STAGE" "$FX"
  exit 0
else
  cp "$FX/gate.log" "${OUT%.zip}.gatefail.log" 2>/dev/null
  echo "GATE FAILED -- exit 1 (log: ${OUT%.zip}.gatefail.log)"
  rm -rf "$STAGE" "$FX"
  exit 1
fi
