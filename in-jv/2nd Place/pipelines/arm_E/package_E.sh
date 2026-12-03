#!/bin/bash
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
#
# package_E.sh: build the submission zip of "arm E" from the averaged model, smoke-test it, and pass it
# on to the official-container checks.
#
# What it is for
#   Arm E is the pipeline behind submission id-3228. soup_E.sh averages its three seeds into one model,
#   the "soup". This script runs on the main host afterwards and turns the soup into a submission zip:
#     1. fetch the soup from the machine that built it and compare its sha256 with the soup receipt;
#     2. line up the payload of submission 2449, an earlier submission whose inference payload (code,
#        tokenizer files, second model) every later zip reuses unchanged;
#     3. build the zip with scripts/package_and_gate.sh, which also runs a 12-clip smoke test (its
#        messages call it the "D19 gate"; a zip has to pass it before upload);
#     4. compare the new zip with the 2449 zip, member by member;
#     5. write a receipt and start gate_E.sh, which replays the zip in the official container.
#
# How it is run
#   package_E.sh                 no arguments; on the main host
#   RUN_GATES=0 package_E.sh     the same, without starting gate_E.sh at the end
#
# What it reads ($P is the work directory on the RAM disk, /dev/shm/E_pkg; $D is work/arm_E in the
# repository)
#   - the soup in work/arm_E/soup on the machine named by ${MDC2_HOST}, and the soup receipt
#     SOUP.receipt.aggregate.json in $D/receipts (a receipt is a short record a step writes when it
#     finishes);
#   - the 2449 payload: its inference code (src2449) and its second model (p2449/model_ind), plus the
#     2449 zip itself for the comparison in step 4;
#   - the environment variables MDC2_HOST (it stands for one of the training machines and must be set)
#     and, optionally, RUN_GATES.
#
# What it writes
#   - $P/E/submission.zip, the submission zip;
#   - in $D/package: progress.log, package_and_gate.stdout (the packager's full output) and the receipt
#     PACKAGE.aggregate.json (path, sha256 and size of the zip, the time, and the soup's sha256).
#
# Exit codes: 2 packager script is not the pinned copy, 3 soup copy failed, 4 soup hash differs from the
# receipt, 5 2449 payload not in place,
# 6 no zip was produced, 7 smoke test not passed.
#
# Please read this file as a record of how the step ran on our own machines: host names and paths are
# placeholders, and it relies on the RAM disk, GPU lock files and staged 2449 payload of the main host.
# The README (sections 4 and 6) gives the portable commands for training, packaging and inference.

set -u
REPO=${LIT_REPO:-$HOME/mozilla-data-collective-competition}

# P is the work directory on the RAM disk and D the arm-E directory in the repository. L1 and L2 are the
# two GPU lock files of this machine. K names a known-hosts file; nothing below uses it.
P=/dev/shm/E_pkg
D=$REPO/work/arm_E
L1=$REPO/work/gpu_horizon.lock
L2=$REPO/work/wer_coordination/gpu_horizon.lock
K=$REPO/work/stage1_curriculum/control/known_hosts
mkdir -p $P/E $D/package $D/gates

# Go on only if the packager script is the copy that ran on our machines (first eight hex digits of its
# md5). scripts/package_and_gate.sh in this package reads its settings from the environment, so its
# checksum is a different one and this check stops the script there.
[ "$(md5sum $REPO/scripts/package_and_gate.sh | cut -c1-8)" = 0180b362 ] || {
    echo packager_pin_mismatch
    exit 2
}

# ---- 1. Fetch the soup and verify it ----
# Copy the soup from the machine that built it. Its sha256 must equal the value recorded in the soup
# receipt. progress.log starts fresh here.
rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=10" ${MDC2_HOST}:$REPO/work/arm_E/soup/ $P/E_soup/ || {
    echo soup_copy_failed
    exit 3
}
EXP=$(python3 -c "import json;print(json.load(open('$D/receipts/SOUP.receipt.aggregate.json'))['model_sha256'])")
GOT=$(sha256sum $P/E_soup/model.safetensors | cut -c1-64)
[ "$EXP" = "$GOT" ] || {
    echo soup_sha_mismatch $EXP $GOT
    exit 4
}
echo "soup verified $GOT" | tee $D/package/progress.log

# ---- 2. Line up the 2449 payload ----
# Two pieces are needed under $P: src2449, the 2449 inference code, and p2449/model_ind, the 2449 second
# model. If they are not there yet, they are taken from /dev/shm/e3_pkg, where the packaging of an earlier
# experiment (E3) had staged them. The copies are hard links (cp -al): both directories are on the same
# RAM disk, so the large model files take no extra space. This script does not unpack the 2449 zip
# itself; if a piece is still missing, it stops.
[ -d $P/src2449 ] || { [ -d /dev/shm/e3_pkg/src2449 ] && cp -al /dev/shm/e3_pkg/src2449 $P/src2449; }
[ -d $P/p2449 ] || { [ -d /dev/shm/e3_pkg/p2449 ] && cp -al /dev/shm/e3_pkg/p2449 $P/p2449; }
[ -d $P/src2449 ] && [ -d $P/p2449/model_ind ] || {
    echo "2449 template not staged (need src2449 + p2449/model_ind)"
    exit 5
}

# ---- 3. Build the zip and run the smoke test ----
# The smoke test uses the GPU, so the packager runs while holding both GPU locks; flock waits up to two
# hours for each. The packager gets the 2449 inference code, the soup (it becomes model/ in the zip), the
# 2449 second model (it becomes model_ind/), the output zip and the track name injv (Indonesian-Javanese).
# The zip path is written relative to the repository root and points to $P/E/submission.zip. The
# packager's full output goes to package_and_gate.stdout.
rm -f $P/E/submission.zip
flock -w 7200 $L1 -c "flock -w 7200 $L2 -c 'cd $REPO && bash scripts/package_and_gate.sh $P/src2449 $P/E_soup $P/p2449/model_ind ../../../dev/shm/E_pkg/E/submission.zip injv'" > $D/package/package_and_gate.stdout 2>&1
rc=$?
echo "package_and_gate rc=$rc" | tee -a $D/package/progress.log

# Copy the packager's summary lines to progress.log, with any audio file names removed from them.
grep -E "^(zip:|sha256|D19 GATE|staged:|pins:|GATE)" $D/package/package_and_gate.stdout |
    sed -E 's/[A-Za-z0-9_-]+\.(wav|flac|mp3)//g' |
    tee -a $D/package/progress.log

# Go on only if the zip exists, is not empty, and the smoke test reported PASS.
[ -s $P/E/submission.zip ] || {
    echo no_zip
    exit 6
}
grep -q "D19 GATE: PASS" $D/package/package_and_gate.stdout || {
    echo d19_not_passed
    exit 7
}

# ---- 4. Compare the zip with the 2449 zip ----
# Record the sha256 and size of the new zip. Then the inline Python program below lists, for both zips,
# every member with its size and CRC, and prints the member counts and the names that differ. It asserts
# that the only difference is model/model.safetensors, the weights. The printed line goes to
# progress.log. A failed assertion is reported as a Python error on standard error; it does not stop
# this script.
chmod 640 $P/E/submission.zip
SHA=$(sha256sum $P/E/submission.zip | cut -c1-64)
BYTES=$(stat -c %s $P/E/submission.zip)
python3 - "$P/E/submission.zip" "$REPO/work/fleet_exactzip_20260922/private/assets/candidate.zip" <<'PYEOF' | tee -a $D/package/progress.log
import zipfile,sys
def table(p):
    z=zipfile.ZipFile(p); return {i.filename:(i.file_size,i.CRC) for i in z.infolist() if not i.filename.endswith('/')}
a,b=table(sys.argv[1]),table(sys.argv[2]); diff=sorted(k for k in set(a)|set(b) if a.get(k)!=b.get(k))
print({'members_E':len(a),'members_2449':len(b),'differing':diff}); assert diff==['model/model.safetensors'],'payload_changed_beyond_weights'
PYEOF

# ---- 5. Write the receipt and start the official-container checks ----
# The receipt records the zip's path, sha256 and size, the time in Hawaii, and the soup's sha256.
echo "{\"archive\":\"$P/E/submission.zip\",\"sha256\":\"$SHA\",\"bytes\":$BYTES,\"packaged_hst\":\"$(TZ=Pacific/Honolulu date +%FT%T)\",\"soup_sha256\":\"$GOT\"}" | tee $D/package/PACKAGE.aggregate.json

# Unless RUN_GATES=0, hand the zip and its sha256 to gate_E.sh (also in this folder). That script
# replays the zip in the official container: paired runs against the 2449 zip on the 372-clip
# development panel, in A-B-B-A order, and one run-time rehearsal on 2,118 clips, the size of the test
# set.
if [ "${RUN_GATES:-1}" = 1 ]; then bash $D/code/gate_E.sh $P/E/submission.zip $SHA; else echo "gates deferred (RUN_GATES=0)"; fi
