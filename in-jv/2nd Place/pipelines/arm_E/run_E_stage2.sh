#!/bin/bash
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
#
# run_E_stage2.sh: run stage 2 (the focus epoch) for one seed of "arm E", starting from a stage-1b model
# that is already in place.
#
# What it is for
#   Arm E is the pipeline behind submission id-3228. Its training has three steps: stage 1 (broad
#   training), stage 1b (a short "breadth insert" epoch) and stage 2 (the focus epoch, on the manifest
#   list of the "champion focus recipe", the focus-epoch recipe of the team's earlier best single model).
#   This script runs stage 2 on its own. It is the same training step as step 4 of run_E.sh, plus two
#   background helpers that keep the RAM disk from filling up:
#     - a "reaper" that deletes a checkpoint's optimizer file as soon as it appears;
#     - a watcher that deletes the stage-1b model once the trainer has loaded it and the main host has
#       confirmed that a copy is archived on Koa, the university HPC cluster used as a checkpoint archive.
#
# How it is run
#   run_E_stage2.sh SEED
#
# What it reads ($W is the seed's work directory on the RAM disk, /dev/shm/E/SEED; $RC is its receipts
# directory)
#   - $W/stage1b/final, the stage-1b model of this seed (the "stage-1b final"), as trained by run_E.sh or
#     assembled by salvage_stage1b.py;
#   - $W/manifests/stage2_manifests.txt, the list of focus manifests written by build_stage_manifests.py;
#   - $RC/stage1b.koa_ok, a marker file that says the Koa copy of the stage-1b final is confirmed. This
#     script only checks for it.
#
# What it writes
#   - $W/stage2/final, the trained model, and $W/stage2.private.log, the trainer's full log;
#   - in $RC: RUN.log, the receipts stage2.receipt.aggregate.json and COMPLETE.aggregate.json (short
#     records with summary values only, written when the step finishes), and the marker stage2.done.
#
# Exit codes: 2 stage-1b final missing, 3 manifest list missing, 5 stage 2 failed.
#
# Please read this file as a record of how the step ran on our own machines: host names and paths are
# placeholders, and it relies on the RAM disk, GPU lock files and training environment of those machines.
# The README (sections 4 and 6) gives the portable commands for training, packaging and inference.

set -u
SEED=$1
R=${LIT_REPO:-$HOME/mozilla-data-collective-competition}
cd $R

# Same layout as run_E.sh: W is the seed's work directory on the RAM disk, RC its receipts directory, and
# temporary files go to the RAM disk. PY is the Python of the training environment; LOCK1 and LOCK2 are
# the two GPU lock files of this machine.
W=/dev/shm/E/$SEED
RC=$R/work/arm_E/receipts/$SEED
mkdir -p $W/tmp $RC
export TMPDIR=$W/tmp
PY=~/venv-lit/bin/python
LOCK1=$R/work/gpu_horizon.lock
LOCK2=$R/work/wer_coordination/gpu_horizon.lock

# ---- Helpers ----

# now: the current time in Hawaii.
now(){ TZ=Pacific/Honolulu date +"%Y-%m-%dT%H:%M:%S %Z"; }

# note MESSAGE: print a time-stamped message and append it to RUN.log.
note(){ echo "$(now) $*" | tee -a $RC/RUN.log; }

# shards DIR: print "file:sha256" for each weight file ("shard") of the model saved in DIR.
shards(){ for f in $1/model-0000*.safetensors; do printf "%s:%s " "$(basename $f)" "$(sha256sum $f | cut -c1-64)"; done; }

# Trainer flags, the same as in run_E.sh: one epoch at learning rate 1e-5, batch size 8 with gradients
# accumulated over 4 batches, label smoothing 0.1. --eval-steps 1000000 puts the trainer's evaluation and
# checkpoint interval far beyond the length of this run.
CH="--clips-root work/jember_clips/clips --language javanese --fold-diacritics --epochs 1 --lr 1e-5 --batch-size 8 --grad-accum 4 --num-workers 8 --label-smoothing 0.1 --save-total-limit 1 --eval-steps 1000000 --seed $SEED"

# ---- 1. Check the inputs ----
# The stage-1b final must be on the RAM disk, and the list of focus manifests must not be empty. The list
# is read into M2 as one space-separated line.
O1=$W/stage1b
O2=$W/stage2
[ -f $O1/final/model-00001-of-00002.safetensors ] || {
    note "FATAL stage1b final missing"
    exit 2
}
M2=$(tr '\n' ' ' < $W/manifests/stage2_manifests.txt)
[ -n "$M2" ] || {
    note "FATAL stage2 manifest list missing"
    exit 3
}

# ---- 2. Wait for the GPU ----
# Open both lock files (file descriptors 8 and 9) and take an exclusive lock on each; flock waits for as
# long as it takes. Then wait until nvidia-smi lists no process computing on the GPU.
exec 8>$LOCK1 9>$LOCK2
note "stage2 runner: waiting for GPU locks"
flock -x 8
flock -x 9
note "locks held"
while nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; do
    note "GPU busy without locks; waiting"
    sleep 60
done

# Start from an empty output directory.
rm -rf $O2
mkdir -p $O2

# ---- 3. Start the two background helpers ----
# Both run until the marker file stage2.done exists (step 4 creates it when the trainer ends).

# The reaper. Once a second it deletes any optimizer.pt inside a checkpoint directory and logs that it
# did. The space returns when the trainer closes the file. Checkpoints are not kept in any case: step 5
# removes them.
( while [ ! -f $RC/stage2.done ]; do
    for f in $O2/checkpoint-*/optimizer.pt; do [ -e "$f" ] && {
        rm -f "$f"
        echo "$(now) reaped $(basename $(dirname $f))/optimizer.pt" >> $RC/RUN.log
    }; done
    sleep 1
done ) &
REAPER=$!

# The watcher. Every 30 seconds it checks two things: the marker stage1b.koa_ok exists, and the trainer's
# progress display in the log has reached step 5 or later, which means the model is loaded and training
# is under way. When both hold, it deletes the stage-1b final, logs that, and ends.
(
    deleted=0
    while [ ! -f $RC/stage2.done ] && [ $deleted = 0 ]; do
        sleep 30
        if [ -f $RC/stage1b.koa_ok ] &&
            tr '\r' '\n' < $O2.private.log 2>/dev/null | grep -a -q -E '^ *([5-9]|[1-9][0-9]+)/[0-9]+ \['
        then rm -rf $O1/final &&
            deleted=1 &&
            echo "$(now) stage1b final removed after load (Koa archive confirmed)" >> $RC/RUN.log; fi
    done ) &
WATCH=$!

# ---- 4. Train ----
# One epoch on the focus manifests, starting from the stage-1b final, with the trainer's default warm-up.
# Everything the trainer prints goes to a private log next to the output directory.
note "stage2 start (shm free $(df -BG /dev/shm | tail -1 | awk '{print $4}'))"
$PY training/finetune_whisper.py --manifest $M2 $CH --model-id $O1/final --output-dir $O2 > $O2.private.log 2>&1
rc=$?

# The trainer has ended: create the marker that stops both helpers, and end them directly as well.
touch $RC/stage2.done
kill $REAPER $WATCH 2>/dev/null

# The stage succeeded if the trainer exited with 0 and the second weight file of the final model exists.
# If not, log how often each error marker appears in the trainer log (short matched fragments, not whole
# lines), release the GPU locks and stop.
[ $rc -eq 0 ] && [ -f $O2/final/model-00002-of-00002.safetensors ] || {
    note "FATAL stage2 rc=$rc: $(grep -a -o -E 'Error[A-Za-z]*|CUDA out of memory|No space left' $O2.private.log | sort | uniq -c | tr '\n' ';')"
    flock -u 8
    flock -u 9
    exit 5
}

# ---- 5. Clean up and write the receipts ----
# Remove the checkpoint directories and the trainer's runs folder (TensorBoard event files); `final` is
# the model that is kept. Then take the last three training-loss, run-time or epoch entries of the log as
# a short summary, and write the stage-2 receipt with the hashes of the final weight files.
rm -rf $O2/checkpoint-* $O2/runs
S2=$(grep -a -o -E "'train_loss': [0-9.]+|'train_runtime': [0-9.]+|'epoch': [0-9.]+" $O2.private.log | tail -3 | tr '\n' ' ')
echo "{\"stage\":\"stage2\",\"seed\":$SEED,\"host\":\"$(hostname)\",\"rc\":$rc,\"final\":\"$O2/final\",\"shards\":\"$(shards $O2/final)\",\"summary\":\"$S2\",\"completed\":\"$(now)\"}" > $RC/stage2.receipt.aggregate.json
note "stage2 done: $S2"

# Training is over: release both GPU locks.
flock -u 8
flock -u 9
note "locks released"

# Mark the seed as complete. soup_E.sh, which averages the weights of the three seeds, runs once all of
# them have this file.
echo "{\"seed\":$SEED,\"status\":\"complete\",\"final\":\"$O2/final\",\"completed\":\"$(now)\"}" > $RC/COMPLETE.aggregate.json
note "COMPLETE"
