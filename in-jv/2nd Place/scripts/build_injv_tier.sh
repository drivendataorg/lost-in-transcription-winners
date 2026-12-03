#!/bin/bash
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
#
# Build "tier80c": the CC-BY (Creative Commons Attribution) YouTube segments whose two
# pseudo-labels (machine transcripts) agree at 0.8 or more.
#
# The chain, from start to finish:
#   1. yt_cc_harvest.py       CC-BY YouTube harvest, licence checked per video (run beforehand)
#   2. segment_long_audio.py  segments of 3-30 s, cut at pauses
#   3. pseudo_label_local.py  pseudo-labels from two of our own fine-tuned Whisper models,
#                             seeds 42 and 1337, run locally
#   4. pl_arbitrate.py        span vote with seed 42 as the pivot, the system the other one is
#                             compared with
#   5. filter_tier.py         agreement >= 0.8, <= 200 tokens and <= 3 words/s (+2)
# On our harvest the chain gave 981 segments; the header of filter_tier.py explains why a re-run
# with today's normaliser gives a few rows fewer. The YouTube captions are not used as targets.
#
# Usage:
#   build_injv_tier.sh AUDIO_DIR OUT_DIR MODEL_SEED42 MODEL_SEED1337
#     AUDIO_DIR       the harvested WAV files (searched recursively)
#     OUT_DIR         working directory; every output below is written here
#     MODEL_SEED42    labelling checkpoint trained with seed 42 (the pivot)
#     MODEL_SEED1337  labelling checkpoint trained with seed 1337
#   Set PY to choose the Python interpreter (default: python3).
#
# Writes into OUT_DIR:
#   clips/, segments/, manifest.tsv     the segments
#   labels_s42.tsv, labels_s1337.tsv    one pseudo-label file per model
#   pl_labels.tsv                       voted text and agreement score per segment
#   tier80c.tsv                         the tier: a clip<TAB>text training manifest
#
# About the two models: MODEL_SEED42 and MODEL_SEED1337 are two of our own earlier fine-tunes, the
# "J'+SB" recipe trained with seeds 42 and 1337 (J' = the label-audited Jember manifest, which the
# write-up calls J'R, and SB = the Suroboyoan corpus). That recipe is pipelines/focus/run_jpsbhv.sh
# without its tier80c slot: Jember x3, the development set x3, the open corpora and Suroboyoan.
# Without these two checkpoints, tier80c can be rebuilt from the segment list
# pipelines/data_prep/tier80c_segments.tsv (video id, start and end of every segment) and the labels
# in the copy of tier80c that we uploaded to the Mozilla Data Collective (youtube_ccby_harvest_tier80c);
# section 3 of the README describes that route.
#
# On the team's machines the two labelling passes ran on separate hosts. This script runs the same
# chain on one host.

# Stop at the first failing step, and on any unset variable.
set -euo pipefail

AUD=$1
# The output directory as an absolute path: the clip paths written below must not depend on the
# working directory of a later step.
mkdir -p "$2"
H=$(realpath "$2")
M42=$3
M1337=$4
PY=${PY:-python3}
# The directory of this script, so the steps below are found from any working directory.
D=$(cd "$(dirname "$0")" && pwd)

# Step 2. Cut the long recordings into segments at pauses
# (ffmpeg silencedetect, -30 dB for 0.4 s; clips of 3-30 s).
$PY "$D/segment_long_audio.py" --audio-dir "$AUD" --out-dir "$H"

# Step 3. Label every segment twice, once with each model.
$PY "$D/pseudo_label_local.py" --model "$M42"   --manifest "$H/manifest.tsv" --language javanese --out "$H/labels_s42.tsv"
$PY "$D/pseudo_label_local.py" --model "$M1337" --manifest "$H/manifest.tsv" --language javanese --out "$H/labels_s1337.tsv"

# Step 4. Compare the two label sets. Seed 42 is the pivot: its normalised text becomes the label,
# and seed 1337 supplies the agreement score.
$PY "$D/pl_arbitrate.py" --track injv --pivot "$H/labels_s42.tsv" --others "$H/labels_s1337.tsv" --out "$H/pl_labels.tsv"

# Step 5. Keep agreement >= 0.8, then apply the token and words-per-second limits.
$PY "$D/filter_tier.py" "$H/pl_labels.tsv" "$H/manifest.tsv" "$H/tier80c.tsv" --min-agree 0.8
