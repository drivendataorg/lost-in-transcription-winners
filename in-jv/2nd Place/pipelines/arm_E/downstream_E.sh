#!/bin/bash
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
# downstream_E.sh - everything that follows arm E training: soup, evaluation, verdict.
#
# Arm E is the pipeline behind submission id-3228. Its three seeds (23, 96, 1337) train on three machines.
# This driver runs in the background on our main machine and takes over when training ends:
#   1. waits until every seed has written its COMPLETE receipt for stage 2, the focus epoch ("receipts"
#      are the small JSON records a step writes when it finishes: hashes, counts, timings);
#   2. copies each seed's receipts to the main machine;
#   3. builds the "soup" - the uniform average of the three seeds' weights - with soup_E.sh;
#   4. (removed for the release: a copy of the checkpoints and the soup to the team's own cluster storage);
#   5. runs the local evaluation, eval_E.sh, on the evaluation machine;
#   6. copies the results back and prints the verdict.
#
# Reads:   MDC2_HOST, MDC6_HOST, MDC3_HOST and MDC7_HOST from the environment: the machines of seeds 23,
#          96 and 1337, and the evaluation machine. The receipts, checkpoints, soup and results are read
#          over ssh from those machines.
# Writes:  work/arm_E/receipts/ on the main machine - DOWNSTREAM.log, the per-seed receipts, the soup
#          receipts and log, VERDICT_E.aggregate.json, DECIDE_e3rule.aggregate.json and EVAL.log;
#          work/arm_E/results/ - the evaluation's score files.
# Run as:  bash downstream_E.sh      (no arguments; in the background, on the main machine)
# Exit:    5 = a seed reported a fatal stage-2 error, 6 = the soup receipt did not arrive.
#
# Please read this file as a record of how the step ran on our own machines: host names and paths are
# placeholders, and it relies on ssh access between those machines. The README (sections 4 to 6) gives
# the portable commands for training, packaging and inference.

set -u
R=${LIT_REPO:-$HOME/mozilla-data-collective-competition}
cd $R
D=$R/work/arm_E
RC=$D/receipts
mkdir -p $RC $D/results

# Helpers: `now` prints the time in Hawaii; `note` prints a timestamped line and appends it to DOWNSTREAM.log.
now() { TZ=Pacific/Honolulu date +"%Y-%m-%dT%H:%M:%S %Z"; }
note() { echo "$(now) $*" | tee -a $RC/DOWNSTREAM.log; }

# Which machine trained which seed (H23 = seed 23, and so on). H7 is the evaluation machine.
H23=${MDC2_HOST}
H96=${MDC6_HOST}
H1337=${MDC3_HOST}
H7=${MDC7_HOST}
note "downstream driver start"

# Step 1 - wait for training. Every two minutes, ask each machine whether its seed has written
# COMPLETE.aggregate.json. If a seed's RUN.log contains "FATAL stage2", stop the driver instead.
# Inside the loops, `set -- $pair` splits a "seed host" pair into $1 (the seed) and $2 (its machine).
while true; do
    n=0
    for pair in "23 $H23" "96 $H96" "1337 $H1337"; do
        set -- $pair
        ssh -o ConnectTimeout=8 -o BatchMode=yes $2 "test -f ~/mozilla-data-collective-competition/work/arm_E/receipts/$1/COMPLETE.aggregate.json" 2>/dev/null &&
            n=$((n+1))
        f=$(ssh -o ConnectTimeout=8 -o BatchMode=yes $2 "grep -a -c 'FATAL stage2' ~/mozilla-data-collective-competition/work/arm_E/receipts/$1/RUN.log 2>/dev/null" 2>/dev/null)
        [ "${f:-0}" -gt 0 ] && {
            note "seed $1 reports FATAL in RUN.log — stopping driver"
            exit 5
        }
    done
    [ $n -eq 3 ] && break
    sleep 120
done
note "all three stage-2 finals complete"

# Step 2 - copy each seed's receipts folder to the main machine.
for pair in "23 $H23" "96 $H96" "1337 $H1337"; do
    set -- $pair
    rsync -a $2:~/mozilla-data-collective-competition/work/arm_E/receipts/$1/ $RC/$1/
done

# Step 3 - build the soup. soup_E.sh runs on seed 23's machine (MDC2); the last four lines of its output are
# logged here. Its receipt, its verification record and its log are then copied over. Without the receipt
# the driver stops; with it, the soup's sha256 goes into the log.
ssh -o ConnectTimeout=10 $H23 "bash ~/mozilla-data-collective-competition/pipelines/arm_E/soup_E.sh" 2>&1 |
    tail -n 4 |
    tee -a $RC/DOWNSTREAM.log
rsync -a $H23:~/mozilla-data-collective-competition/work/arm_E/receipts/SOUP.receipt.aggregate.json $H23:~/mozilla-data-collective-competition/work/arm_E/receipts/SOUP_VERIFY.aggregate.json $H23:~/mozilla-data-collective-competition/work/arm_E/receipts/SOUP.log $RC/ 2>/dev/null
[ -f $RC/SOUP.receipt.aggregate.json ] || {
    note "FATAL soup receipt missing"
    exit 6
}
SS=$(python3 -c "import json;print(json.load(open('$RC/SOUP.receipt.aggregate.json'))['model_sha256'])")
note "soup sha256 $SS"

# Step 5 - evaluate. eval_E.sh runs on the evaluation machine (MDC7); the last 60 lines of its output are
# logged here. "Native" means the decode runs directly on that machine's GPU, not in the official container.
note "starting native evaluation on MDC7"
ssh -o ConnectTimeout=10 $H7 "bash ~/mozilla-data-collective-competition/pipelines/arm_E/eval_E.sh" 2>&1 |
    tail -n 60 |
    tee -a $RC/DOWNSTREAM.log

# Step 6 - bring the outcome back: first the results folder, leaving out anything named "private" (the
# per-clip error counts), then the verdict, the record of the four-check decision and the evaluation log.
rsync -a --exclude 'private' $H7:~/mozilla-data-collective-competition/work/arm_E/results/ $D/results/ 2>/dev/null
rsync -a $H7:~/mozilla-data-collective-competition/work/arm_E/receipts/VERDICT_E.aggregate.json $H7:~/mozilla-data-collective-competition/work/arm_E/receipts/DECIDE_e3rule.aggregate.json $H7:~/mozilla-data-collective-competition/work/arm_E/receipts/EVAL.log $RC/ 2>/dev/null
note "DOWNSTREAM DONE"
[ -f $RC/VERDICT_E.aggregate.json ] && cat $RC/VERDICT_E.aggregate.json
