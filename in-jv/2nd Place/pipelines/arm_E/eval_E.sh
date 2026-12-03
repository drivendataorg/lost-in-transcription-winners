#!/bin/bash
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# eval_E.sh - score the arm E model on our local panels and write its "ship" verdict.
#
# Arm E is the pipeline behind submission id-3228. Its three seeds are averaged into one model, the
# "soup". This script decodes the soup together with a reference model, C2s2 (the three-seed soup of the
# earlier submission 3006), in a single run, so every comparison is paired: same clips, same machine,
# same session. The evaluation is "native": the inference code runs directly on this machine's GPU, not
# inside the official competition container (gate_E.sh covers that part).
#
# What it does, in order:
#   1. checks that the soup is present and that the reference model is the expected file (sha256);
#   2. decodes and scores both models with run_cases_E.py;
#   3. applies the four checks of decide_E.py;
#   4. adds a fifth check on the Betawi panel and writes the verdict, whose SHIP flag is true only when
#      every check passes.
#
# Reads:   the soup ($S) and the reference model ($REF), both staged on this machine's RAM disk.
# Writes:  work/arm_E/receipts/EVAL.log                       timestamped progress notes
#          work/arm_E/receipts/eval.private.log               full output of the decode run
#          work/arm_E/receipts/DECIDE_e3rule.aggregate.json   result of the four checks
#          work/arm_E/receipts/VERDICT_E.aggregate.json       all five checks and the SHIP flag
#          (run_cases_E.py and decide_E.py also write their own files under work/arm_E/results/e_arm/)
# Run as:  bash pipelines/arm_E/eval_E.sh      (no arguments)
#          It runs on the evaluation machine (MDC7). downstream_E.sh starts it over ssh after the soup step.
# Exit:    2 = soup missing, 3 = reference hash mismatch, 4 = the decode run exited with an error.
#
# Please read this file as a record of how the step ran on our own machines: host names and paths are
# placeholders, and it relies on models, fixtures and tools staged on those machines. The README
# (sections 4 to 6) gives the portable commands for training, packaging and inference.

set -u
R=${LIT_REPO:-$HOME/mozilla-data-collective-competition}
cd $R
# The Python of our "parity" environment, which mirrors the package versions of the official runtime.
PY=~/venv-parity/bin/python
RC=$R/work/arm_E/receipts
mkdir -p $RC

# Helpers: `now` prints the time in Hawaii; `note` prints a timestamped line and appends it to EVAL.log.
now() { TZ=Pacific/Honolulu date +"%Y-%m-%dT%H:%M:%S %Z"; }
note() { echo "$(now) $*" | tee -a $RC/EVAL.log; }

# The two models: S is the arm E soup (the candidate, "cand"), REF is the C2s2 reference.
S=/dev/shm/E/soup
REF=/dev/shm/errpost/refs/C2s2

# Step 1 - check the inputs. The soup must be present, and the reference model must match its pinned sha256.
[ -f $S/model.safetensors ] || {
    note "FATAL soup missing on $(hostname)"
    exit 2
}
rs=$(sha256sum $REF/model.safetensors | cut -c1-64)
[ "$rs" = "a45656d9a6d9eea5a2a9763f86de54e85557fa69109f528e11a4b7e5965333d1" ] || {
    note "FATAL C2s2 reference sha mismatch $rs"
    exit 3
}
note "eval start: soup sha $(sha256sum $S/model.safetensors | cut -c1-16), c2s2 ref verified"

# Step 2 - decode and score both models with run_cases_E.py, under the run name "e_arm". Three panels:
#   panel372  the 372 clips of the development set, decoded twice per model
#   other512  512 clips of TTS-voice audio, decoded twice per model
#   betawi    the 250-clip held-out Betawi panel, decoded once per model
# The runner's whole output goes to eval.private.log; EVAL.log only gets its exit code.
$PY pipelines/arm_E/run_cases_E.py --models cand=$S,c2s2=$REF --repeats 2 --views panel372,other512,betawi --run-id e_arm > $RC/eval.private.log 2>&1
rc=$?
note "run_cases rc=$rc"

# If the runner exited with an error, copy only the error markers from its output into EVAL.log and stop:
# "AssertionError" with some of the text after it, and other "Error..." tokens, counted, five lines at most.
# Errors that the runner catches itself, such as a failed pin check or a failed decode, do not end up here:
# it records them in its STATUS file and still exits 0. The missing scores then show up below as an
# INCOMPLETE decision or a failed check.
[ $rc -eq 0 ] || {
    grep -a -o -E "AssertionError[^\n]{0,80}|Error[A-Za-z]*" $RC/eval.private.log |
        sort |
        uniq -c |
        head -5 |
        tee -a $RC/EVAL.log
    exit 4
}

# Step 3 - apply the ship rule. decide_E.py reads the score files of run "e_arm" and prints its four checks
# as JSON. ("E3" in the names below is the earlier experiment those four checks were first written for.)
$PY pipelines/arm_E/decide_E.py e_arm > $RC/DECIDE_e3rule.aggregate.json 2>>$RC/EVAL.log
note "decide_e3 (E3 rule) written"

# Step 4 - write the verdict. The embedded Python below:
#   - takes the checks from DECIDE_e3rule.aggregate.json (there are none if that decision was INCOMPLETE,
#     and SHIP then rests on B5 alone);
#   - adds check B5: on the Betawi panel the candidate may have at most 30 more word errors than the
#     reference (the check is false if either Betawi score is missing);
#   - sets SHIP to true only if every value in the combined checks is truthy. One of those values,
#     B4_worst_clip_abs_delta, is a number rather than a flag, so a worst-clip difference of 0 also
#     makes SHIP false;
#   - prints the verdict, which `tee` also saves as VERDICT_E.aggregate.json.
$PY - <<'PYEOF' | tee $RC/VERDICT_E.aggregate.json
import json, os
from pathlib import Path
R=Path(os.environ.get('LIT_REPO', os.path.expanduser('~/mozilla-data-collective-competition')))
D=R/'work/arm_E/results/e_arm'; RC=R/'work/arm_E/receipts'
def err(tag,key):
    p=D/f'{tag}.score.json'
    return json.loads(p.read_text())['metrics'][key]['errors'] if p.exists() else None
base=json.loads((RC/'DECIDE_e3rule.aggregate.json').read_text())
bet={m:err(f'betawi_r1_{m}','betawi') for m in ('cand','c2s2')}
c=dict(base.get('checks',{}))
c['B5_betawi_le_c2s2_plus_30']=(bet['cand'] is not None and bet['c2s2'] is not None and bet['cand']<=bet['c2s2']+30)
ship=all(c.values()) if c else False
out={'run':'e_arm','inputs':base.get('inputs'),'betawi':bet,'max_abs_clip_delta_vs_c2s2':base.get('max_abs_clip_delta_vs_c2s2'),'top3_excluded_delta_vs_c2s2':base.get('top3_excluded_delta_vs_c2s2'),'checks':c,'SHIP':ship}
print(json.dumps(out,indent=1))
PYEOF
note "VERDICT written"
