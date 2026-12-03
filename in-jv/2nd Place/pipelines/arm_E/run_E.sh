#!/bin/bash
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
#
# run_E.sh: train one seed of "arm E" on one GPU machine.
#
# What it is for
#   Arm E is the pipeline behind submission id-3228. It adds a short extra epoch between the broad first
#   training stage (stage 1) and the final focus epoch. This runner does the two remaining training steps
#   for one seed, one after the other:
#     stage 1b  the "breadth insert": one short epoch over two late-arriving corpora (Errington field
#               recordings, Lumajang-ASR) mixed with an equal-size replay sample of stage-1 data;
#     stage 2   the focus epoch: one epoch on the manifest list of the "champion focus recipe", the
#               focus-epoch recipe of the team's earlier best single model.
#
# How it is run
#   run_E.sh SEED
#
# What it reads
#   - the seed's stage-1 model (the "parent"). It must already be in $W/parent/stage1, where $W is the
#     seed's work directory on the RAM disk (/dev/shm/E/SEED). Stage 1 itself is trained elsewhere
#     (see the README);
#   - the training data named in the manifests that step 1 builds.
#
# What it writes
#   - in $W: the manifests, the two trained models (stage1b/final and stage2/final) and the trainer's
#     full logs (*.private.log);
#   - in $RC, the seed's receipts directory: RUN.log and small JSON receipts. A receipt is a short record
#     a step writes when it finishes. These hold summary values only (counts, weight-file hashes, timings),
#     which "aggregate" in their file names marks.
#
# Exit codes: 2 parent model missing, 3 manifest build failed, 4 stage 1b failed, 5 stage 2 failed.
#
# Related scripts in this folder
#   build_stage_manifests.py  builds the manifests (step 1)
#   salvage_stage1b.py        assembles the stage-1b final from the last checkpoint when the trainer's
#                             final save runs out of space (this runner then stops with exit code 4)
#   run_E_stage2.sh           runs stage 2 on its own, from a stage-1b final that is already in place
#
# Please read this file as a record of how the step ran on our own machines: host names and paths are
# placeholders, and it relies on the RAM disk, GPU lock files and training environment of those machines.
# The README (sections 4 and 6) gives the portable commands for training, packaging and inference.

set -u
SEED=$1
R=${LIT_REPO:-$HOME/mozilla-data-collective-competition}
cd $R

# W is the work directory on the RAM disk and RC the receipts directory. Temporary files go to the RAM
# disk as well.
W=/dev/shm/E/$SEED
RC=$R/work/arm_E/receipts/$SEED
mkdir -p $W/tmp $RC
export TMPDIR=$W/tmp

# The Python of the training environment, and the two GPU lock files of this machine (see step 2).
PY=~/venv-lit/bin/python
LOCK1=$R/work/gpu_horizon.lock
LOCK2=$R/work/wer_coordination/gpu_horizon.lock

# ---- Helpers ----

# now: the current time in Hawaii.
now(){ TZ=Pacific/Honolulu date +"%Y-%m-%dT%H:%M:%S %Z"; }

# note MESSAGE: print a time-stamped message and append it to RUN.log.
note(){ echo "$(now) $*" | tee -a $RC/RUN.log; }

# shm_free: free space on the RAM disk, in whole GiB.
shm_free(){ df -BG /dev/shm | tail -1 | awk '{print $4}' | tr -d G; }

# need_shm N: wait until at least N GiB are free on the RAM disk, checking every two minutes.
need_shm(){ while [ "$(shm_free)" -lt "$1" ]; do
    note "waiting: /dev/shm free $(shm_free) GiB < $1"
    sleep 120
done; }

# Trainer flags shared by both stages: one epoch at learning rate 1e-5, batch size 8 with gradients
# accumulated over 4 batches, label smoothing 0.1. --eval-steps 1000000 puts the trainer's evaluation and
# checkpoint interval far beyond the length of these runs.
CH="--clips-root work/jember_clips/clips --language javanese --fold-diacritics --epochs 1 --lr 1e-5 --batch-size 8 --grad-accum 4 --num-workers 8 --label-smoothing 0.1 --save-total-limit 1 --eval-steps 1000000 --seed $SEED"

# shards DIR: print "file:sha256" for each weight file ("shard") of the model saved in DIR.
shards(){ for f in $1/model-0000*.safetensors; do printf "%s:%s " "$(basename $f)" "$(sha256sum $f | cut -c1-64)"; done; }

note "runner start seed $SEED host $(hostname)"

# ---- 0. The starting model ----
# Stage 1b starts from this seed's stage-1 model, the "parent". Stop if it is not on the RAM disk;
# otherwise log the hashes of its weight files.
P=$W/parent/stage1
[ -f $P/model-00001-of-00002.safetensors ] || {
    note "FATAL parent missing at $P"
    exit 2
}
note "parent shards $(shards $P)"

# ---- 1. Manifests ----
# Build the stage-1b manifest and the list of stage-2 manifests in $W/manifests. The builder's one-line
# summary becomes a receipt, and its error output stays in a private log on the RAM disk. On the training
# machines the builder had its input locations set inside it, so it is called with SEED and OUT_DIR only;
# build_stage_manifests.py in this folder takes them as options (see its docstring and the README).
$PY $R/pipelines/arm_E/build_stage_manifests.py $SEED $W/manifests > $RC/STAGE_MANIFESTS.aggregate.json 2> $W/build.private.log || {
    note "FATAL manifest build failed: $(tail -c 300 $W/build.private.log)"
    exit 3
}
note "manifests: $(cat $RC/STAGE_MANIFESTS.aggregate.json)"

# ---- 2. Wait for the GPU ----
# Open both lock files (file descriptors 8 and 9) and take an exclusive lock on each. flock waits for as
# long as it takes. The locks stay held until they are released at the end of stage 2.
exec 8>$LOCK1 9>$LOCK2
note "waiting for GPU locks"
flock -x 8
flock -x 9
note "locks held"

# A process may still be computing on the GPU without holding the locks. Wait until nvidia-smi lists none.
while nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; do
    note "GPU busy without locks; waiting"
    sleep 60
done

# ---- 3. Stage 1b (the breadth insert) ----
# Wait for at least 9 GiB of free RAM disk and clear any earlier output. Then train one epoch on
# stage1b.tsv, starting from the parent model, with a 20-step warm-up. Everything the trainer prints goes
# to a private log.
need_shm 9
O1=$W/stage1b
rm -rf $O1
note "stage1b start"
$PY training/finetune_whisper.py --manifest $W/manifests/stage1b.tsv $CH --warmup-steps 20 --model-id $P --output-dir $O1 > $W/stage1b.private.log 2>&1
rc=$?

# The stage succeeded if the trainer exited with 0 and the first weight file of the final model exists.
# If not, log how often each error marker appears in the trainer log (short matched fragments, not whole
# lines) and stop.
[ $rc -eq 0 ] && [ -f $O1/final/model-00001-of-00002.safetensors ] || {
    note "FATAL stage1b rc=$rc (log tail classes): $(grep -a -o -E 'Error[A-Za-z]*|error: [a-z_ ]{0,40}|CUDA out of memory' $W/stage1b.private.log | sort | uniq -c | tr '\n' ';')"
    exit 4
}

# Remove the trainer's checkpoint directories; `final` is the model that is kept. Then take the last
# three training-loss, run-time or step-count entries of the log as a short summary, and write the
# stage-1b receipt.
rm -rf $O1/checkpoint-*
S1=$(grep -a -o -E "train_loss[^,}]*|'train_runtime': [0-9.]+|global_step[^,}]*" $W/stage1b.private.log | tail -3 | tr '\n' ' ')
echo "{\"stage\":\"stage1b\",\"seed\":$SEED,\"host\":\"$(hostname)\",\"rc\":$rc,\"final\":\"$O1/final\",\"shards\":\"$(shards $O1/final)\",\"summary\":\"$S1\",\"completed\":\"$(now)\"}" > $RC/stage1b.receipt.aggregate.json
note "stage1b done: $S1"

# The parent model has done its job: free its space on the RAM disk.
rm -rf $W/parent

# ---- 4. Stage 2 (the focus epoch) ----
# Same pattern as stage 1b. The manifests are the 16 paths in stage2_manifests.txt, joined into one
# line. Training starts from the stage-1b final and uses the trainer's default warm-up.
need_shm 9
O2=$W/stage2
rm -rf $O2
M2=$(tr '\n' ' ' < $W/manifests/stage2_manifests.txt)
note "stage2 start"
$PY training/finetune_whisper.py --manifest $M2 $CH --model-id $O1/final --output-dir $O2 > $W/stage2.private.log 2>&1
rc=$?
[ $rc -eq 0 ] && [ -f $O2/final/model-00001-of-00002.safetensors ] || {
    note "FATAL stage2 rc=$rc: $(grep -a -o -E 'Error[A-Za-z]*|CUDA out of memory' $W/stage2.private.log | sort | uniq -c | tr '\n' ';')"
    exit 5
}
rm -rf $O2/checkpoint-*
S2=$(grep -a -o -E "train_loss[^,}]*|'train_runtime': [0-9.]+|global_step[^,}]*" $W/stage2.private.log | tail -3 | tr '\n' ' ')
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
