#!/bin/bash
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
#
# run_jpsbhv.sh - the focus recipe: one epoch of whisper-large-v3 fine-tuning on the 16 focus manifests, for one
# seed, followed by an FP16 copy of the result and a decode of three small evaluation probes.
#
#   Usage: run_jpsbhv.sh SEED TIER      (TIER = the manifest of the tier80c segments, i.e. the CC-BY YouTube
#                                        segments whose two pseudo-labels agree at 0.8 or better)
#
# This is the record of how the step ran on one of the team's machines, from the root of the working repository,
# so the paths in it (work/..., ~/opendata/..., ~/venv-lit) are ours; the README gives the portable command.
#
# Where it fits: the MIX line is the list, in order, of the 16 focus manifests the README refers to (cleaned
# Jember three times, FLEURS Javanese and Indonesian, LibriVox, Lumajang TTS, the development set three times,
# Semarang, OpenSLR 41, Common Voice Indonesian and Javanese, Suroboyoan, and tier80c), and JCOMMON holds the
# trainer flags. Here the epoch starts from openai/whisper-large-v3. The focus epoch of submission id-3228
# ("arm E") trains on this same list with the same flags, starting from a stage-1b (breadth-insert) checkpoint.
#
# In the run's own names, J' is the label-audited Jember manifest (JC; the write-up calls it J'R), SB is
# Suroboyoan and HV the YouTube harvest
# tier (tier80c); the output folder ft-t2JpSBHV-s<SEED> carries those letters and the seed.
#
# What the script does, top to bottom:
#   - exits quietly (status 0) if the root disk has less than 60 GB free;
#   - defines fp16(): saves an FP16 copy of a finished run's final model and processor as final-fp16, then
#     deletes the optimizer state, the checkpoints and the FP32 final model;
#   - defines score(): decodes each evaluation probe (manifest:output-folder pairs in JV_PROBES) with
#     scripts/pseudo_label_local.py, skipping any probe whose prediction file already exists;
#   - trains one epoch on MIX with JCOMMON (trainer log in ~/opendata/jpsbhv_s<SEED>.log, model in
#     work/ft-t2JpSBHV-s<SEED>), prints the trainer's row-count lines, then runs fp16() and score().
#
# The text below the marker is byte for byte the file that ran: keep line 1, delete line 2 down to and including
# the marker line, and its sha256 equals the value recorded for work/run_jpsbhv.sh in the PINNED table of
# pipelines/stage1_curriculum/train_controller.py.
# ---- The text below this line is unchanged from the run. ----
# D426: J'+SB full-data recipe (run_jpsb.sh, D326) + the cleaned harvest tier x1. run_jpsbhv.sh SEED TIER
set -u; cd /home/exouser/mozilla-data-collective-competition; PY=~/venv-lit/bin/python; SEED=$1; TIER=$2
free=$(df --output=avail -B1G / | tail -1 | tr -d ' '); [ "$free" -ge 60 ] || { echo "DISK GUARD ${free} GB; JPSBHV ABORTED"; exit 0; }
fp16 () { $PY - "$1" <<'PYEOF'
import sys, torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
d=sys.argv[1]; m=WhisperForConditionalGeneration.from_pretrained(f"{d}/final", dtype=torch.float16); m.save_pretrained(f"{d}/final-fp16")
WhisperProcessor.from_pretrained(f"{d}/final").save_pretrained(f"{d}/final-fp16"); print("fp16 ok")
PYEOF
find "$1" -name "optimizer.pt" -delete; rm -rf "$1"/checkpoint-* "$1"/final; }
JV_PROBES="work/eval_short/manifest.tsv:work/evalshort_preds work/semarang_probe.tsv:work/semprobe work/bojonegoro_probe.tsv:work/bojprobe_preds"
score () { model=$1; name=$2; lang=$3; probes=$4
  for probe in $probes; do man=${probe%%:*}; pd=${probe#*:}; mkdir -p $pd
    [ -s "$pd/$name.tsv" ] || $PY scripts/pseudo_label_local.py --model $model --manifest $man --language $lang --out $pd/$name.tsv 2>&1 | tail -1
  done; }
JC=work/label_audit/jember_clean.tsv; D=work/dev_train/manifest.tsv; SB=work/suroboyoan_manifest.tsv
MIX="$JC $JC $JC work/fleurs_jv_train.tsv work/fleurs_id_train.tsv work/librivox_train.tsv work/mdc_lumajang/manifest.tsv $D $D $D work/mdc_semarang/manifest_noprobe.tsv work/slr41_manifest.tsv work/cv_id/manifest.tsv work/cv_jv_spont/manifest.tsv $SB $TIER"
JCOMMON="--clips-root work/jember_clips/clips --model-id openai/whisper-large-v3 --language javanese --fold-diacritics --epochs 1 --lr 1e-5 --batch-size 8 --grad-accum 4 --num-workers 8 --label-smoothing 0.1 --save-total-limit 1"
OUT=work/ft-t2JpSBHV-s$SEED
echo "--- J'+SB+HV seed $SEED train start $(date -u) (tier rows $(($(wc -l < $TIER)-1)), free ${free} GB) ---"
$PY training/finetune_whisper.py --manifest $MIX $JCOMMON --seed $SEED --output-dir $OUT > ~/opendata/jpsbhv_s$SEED.log 2>&1; echo "trainer exit $?"
grep -aE "DROPPED|Train utterances" ~/opendata/jpsbhv_s$SEED.log | head -2
[ -d $OUT/final ] && fp16 $OUT
[ -d $OUT/final-fp16 ] && score $OUT/final-fp16 JpSBHV-s$SEED javanese "$JV_PROBES"
echo "JPSBHV S$SEED DONE $(date -u)"
