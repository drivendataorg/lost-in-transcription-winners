#!/bin/bash
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
#
# soup_E.sh: average the three seeds of "arm E" into one model (the "soup") and check the result.
#
# What it is for
#   Arm E is the pipeline behind submission id-3228. Its three seeds (23, 96 and 1337) are trained on
#   three different machines. This script runs on the machine that trained seed 23, once all three seeds
#   have their COMPLETE receipt (the short record a runner writes when it finishes). It fetches the other
#   two stage-2 models, averages the three sets of weights with scripts/weight_soup.py (a uniform mean,
#   computed in FP32 and saved in FP16), verifies the averaged model, and copies it to the places where
#   the next steps look for it.
#
# How it is run
#   soup_E.sh          (no arguments; on the seed-23 machine, which the log messages call MDC2)
#
# What it reads
#   - the stage-2 final model of each seed: seed 23 from this machine's RAM disk, seeds 96 and 1337 over
#     ssh from the machines named by ${MDC6_HOST} and ${MDC3_HOST};
#   - the environment variables MDC3_HOST, MDC6_HOST and MDC7_HOST, which stand for three of the training
#     machines. They must be set: the script stops at an unset variable.
#
# What it writes
#   - /dev/shm/E/soup, the averaged model. It is also copied to work/arm_E/soup on this machine's disk
#     and to the RAM disk of ${MDC7_HOST}, the evaluation machine;
#   - in $RC (work/arm_E/receipts): SOUP.log, soup.private.log (the full output of weight_soup.py),
#     SOUP_VERIFY.aggregate.json (the result of the checks) and SOUP.receipt.aggregate.json (the sha256
#     of the averaged weights and the three member paths).
#
# Exit codes: 2 a member model is missing, 3 the averaging failed, 4 the verification failed.
#
# Please read this file as a record of how the step ran on our own machines: host names and paths are
# placeholders, and it relies on ssh access between those machines. The README (sections 4 and 6) gives
# the portable commands for training, packaging and inference.

set -u
R=${LIT_REPO:-$HOME/mozilla-data-collective-competition}
cd $R

# PY is the Python of the training environment, G the RAM-disk directory where the other seeds' models
# are gathered, and RC the receipts directory.
PY=~/venv-lit/bin/python
G=/dev/shm/E/gather
RC=$R/work/arm_E/receipts

# now: the current time in Hawaii.
now(){ TZ=Pacific/Honolulu date +"%Y-%m-%dT%H:%M:%S %Z"; }

# note MESSAGE: print a time-stamped message and append it to SOUP.log.
note(){ echo "$(now) $*" | tee -a $RC/SOUP.log; }

mkdir -p $G $RC
note "soup start on $(hostname), shm free $(df -BG /dev/shm | tail -1 | awk '{print $4}')"

# ---- 1. Gather the three models ----
# Each pair is "seed host". For a seed that is not in the gather directory yet, stream its stage-2 final
# from that host's RAM disk with tar over ssh and unpack it here.
for pair in "96 ${MDC6_HOST}" "1337 ${MDC3_HOST}"; do
    set -- $pair
    [ -f $G/$1/final/model-00001-of-00002.safetensors ] || {
        mkdir -p $G/$1
        ssh -o ConnectTimeout=10 $2 "tar -C /dev/shm/E/$1/stage2 -cf - final" |
            tar -xf - -C $G/$1 &&
            note "gathered seed $1"
    }
done

# The three members of the soup: seed 23 is local, the other two were just gathered. Stop if the first
# weight file of any of them is missing.
M23=/dev/shm/E/23/stage2/final
M96=$G/96/final
M1337=$G/1337/final
for m in $M23 $M96 $M1337; do [ -f $m/model-00001-of-00002.safetensors ] || {
    note "FATAL member missing $m"
    exit 2
}; done

# ---- 2. Average the weights ----
# weight_soup.py loads each model in FP32, takes the uniform mean of every tensor, and saves the result
# in FP16. The config and the tokenizer and preprocessor files are taken from the seed-23 model. The
# script's full output goes to a private log; on failure the last 200 bytes of that log are noted.
OUT=/dev/shm/E/soup
rm -rf $OUT
$PY scripts/weight_soup.py --model $M23 --model $M96 --model $M1337 --out $OUT --processor-from $M23 > $RC/soup.private.log 2>&1 || {
    note "FATAL weight_soup rc=$? $(tail -c 200 $RC/soup.private.log)"
    exit 3
}

# ---- 3. Verify the soup ----
# The inline Python program below gets the soup directory and the seed-23 model directory. It loads
# every tensor of the soup and checks four things:
#   - there are exactly 1,259 tensors;
#   - every value is finite (no NaN, no infinity);
#   - the tensor names are the same as in the seed-23 model;
#   - the output projection (proj_out.weight) is either absent or equal to the decoder's token embedding,
#     the two being one shared ("tied") weight in Whisper.
# The results, with the data types and file names, are saved as SOUP_VERIFY.aggregate.json. If a check
# fails, the program ends with an error and the script stops.
$PY - "$OUT" "$M23" <<'PYEOF' > $RC/SOUP_VERIFY.aggregate.json || { note "FATAL soup verify"; exit 4; }
import sys, json, torch
from safetensors.torch import load_file
from pathlib import Path
out=Path(sys.argv[1]); mem=Path(sys.argv[2])
files=sorted(out.glob("*.safetensors")); t={}
for f in files: t.update(load_file(str(f)))
n=len(t); finite=all(torch.isfinite(v).all().item() for v in t.values()); dt={str(v.dtype) for v in t.values()}
mfiles=sorted(mem.glob("*.safetensors")); mt={}
for f in mfiles: mt.update(load_file(str(f)))
keys_equal=set(mt)==set(t)
tied='proj_out.weight' not in t or torch.equal(t['proj_out.weight'].float(), t['model.decoder.embed_tokens.weight'].float())
json.dump({'tensors':n,'finite':finite,'dtypes':sorted(dt),'keys_equal_member':keys_equal,'proj_out_tied_or_absent':tied,'files':[f.name for f in files]},sys.stdout,indent=1)
assert n==1259 and finite and keys_equal and tied
PYEOF

# Log the verification result and the sha256 of the averaged weights, then write the soup receipt.
note "soup verified: $(tr -d '\n ' < $RC/SOUP_VERIFY.aggregate.json | cut -c1-200)"
SS=$(sha256sum $OUT/model.safetensors | cut -c1-64)
note "soup model.safetensors sha256 $SS"
echo "{\"soup\":\"$OUT\",\"model_sha256\":\"$SS\",\"members\":{\"23\":\"$M23\",\"96\":\"$M96\",\"1337\":\"$M1337\"},\"completed\":\"$(now)\"}" > $RC/SOUP.receipt.aggregate.json

# ---- 4. Keep two copies ----
# One copy goes to this machine's disk, which is where package_E.sh fetches the soup from. The other is
# streamed to the RAM disk of the evaluation machine; that command prints the sha256 computed on the far
# side, and the value is added to SOUP.log.
cp -r $OUT $R/work/arm_E/soup &&
    note "soup persisted on MDC2 root ($(sha256sum $R/work/arm_E/soup/model.safetensors | cut -c1-16))"
tar -C /dev/shm/E -cf - soup |
    ssh -o ConnectTimeout=10 ${MDC7_HOST} "mkdir -p /dev/shm/E && tar -xf - -C /dev/shm/E && sha256sum /dev/shm/E/soup/model.safetensors | cut -c1-64" |
    tee -a $RC/SOUP.log
note "SOUP DONE"
