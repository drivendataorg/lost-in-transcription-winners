#!/bin/bash
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
#
# run_alignment.sh - the Errington transcript repair, stage by stage.
#
# What it is for
#   The Errington field recordings come with typed transcripts that have no time stamps. This pipeline
#   places the transcript in time with a forced aligner (MMS_FA), cuts candidate clips, checks each clip
#   against recogniser output, sorts the clips into agreement tiers (GOLD, SILVER, ...) and exports audio
#   clips with one manifest per tier.
#
# How it relates to the original run
#   On our machines these stages were started by session runners written for those machines (GPU leases,
#   RAM-disk work directories, copies between hosts). This script gives the same stage order and the
#   same arguments as one sequence, with every path passed in as an argument.
#
#   Two of its inputs are made outside the script, and the tiers depend on both:
#     * the recogniser model of stages C and G. The run used our own fine-tuned Whisper model "C2s2"
#       (the three-seed weight average of the two-stage curriculum behind our earlier submission
#       3006). Any Whisper model directory that decode.py can load fits here; the tiers then follow
#       that model's output.
#     * the sentences of a third-party recogniser ("ThirdSrc"), used in stage H only as an agreement
#       check, together with its quality-check summary.
#   README.md §3 (the Errington v3 row and its note) describes the row lists that came out of the run.
#
# Usage
#   run_alignment.sh WORK_DIR TRANSCRIPT_ZIP AUDIO_NAMES_TXT RECOGNISER_MODEL_DIR
#                    THIRD_SRC_DIR THIRD_SRC_QC_JSON
#
#   WORK_DIR              every stage reads and writes here. Before the run it must contain audio16k/
#                         with the 29 recording sides as 16 kHz mono WAV files rec01.wav ... rec29.wav
#                         (recNN is line NN of AUDIO_NAMES_TXT), and the directories tiering3/ and
#                         final/, which tiering3.py and merge_tiers.py write into but do not create.
#                         The end products land in export/ (audio clips, manifests, SHA256SUMS); the
#                         tier files are in tiering/, tiering3/ and final/.
#   TRANSCRIPT_ZIP        zip archive with the DOCX transcripts
#   AUDIO_NAMES_TXT       the recording names, one per line, in catalogue order
#   RECOGNISER_MODEL_DIR  the Whisper model directory that decode.py loads
#   THIRD_SRC_DIR         directory whose out/*.json files hold the third recogniser's sentences
#   THIRD_SRC_QC_JSON     quality-check summary for those files (it names the chunks to ignore)
#
#   Set PY to choose the Python interpreter (default: python3). A CUDA GPU is expected for stages
#   B, C, D and G.
set -euo pipefail

# The six arguments, in the order of the usage line above.
W=$1
ZIP=$2
NAMES=$3
MODEL=$4
G=$5
QC=$6

# C is the directory of this script, where the stage scripts live. P is the Python interpreter.
C=$(cd "$(dirname "$0")" && pwd)
P=${PY:-python3}

# All relative paths below are inside the work directory.
cd "$W"

# 0. Transcripts. clean_transcripts.py reads the DOCX files from the zip and writes cleaned word tokens
#    per document and per recording into text/. apply_mapping_fix.py then assigns one more document,
#    whose text runs across two recording sides: it rebuilds the transcripts of rec05 and rec07.
$P "$C/clean_transcripts.py" --zip "$ZIP" --audio-names "$NAMES" --out text
$P "$C/apply_mapping_fix.py" text

# A. Pause-bounded windows over each recording (CPU only), then the list of those windows as the
#    segments of the first recogniser pass.
$P "$C/windows.py" --audio-dir audio16k --out windows
$P "$C/make_segments.py" --windows-dir windows --out segments_p1.json

# B. MMS_FA emissions: the aligner model's frame-by-frame letter log-probabilities for each recording,
#    computed in 10 s pieces with 2 s of context on both sides.
$P "$C/mms_emit.py" --audio-dir audio16k --out emissions --win 10 --ctx 2 --device cuda

#    Pair lists for the alignment. The "true" pairs match each recording with its own transcript. The
#    "null" pairs are a rotation: each recording gets the transcript of the previous recording in the
#    list (the first one gets the last). Their scores show what a wrong transcript can reach;
#    make_clips.py turns them into null score percentiles, which tiering.py reports next to its score bar.
ls text/rec*.transcript.json | sed 's#text/##; s#\.transcript\.json##' | sort > rec_with_text.txt
awk '{print $1"\t"$1"\ttrue"}' rec_with_text.txt > pairs_true.tsv
awk '{recs[NR]=$1} END{for(i=1;i<=NR;i++){j=(i==1)?NR:i-1; print recs[i]"\t"recs[j]"\tnull"}}' rec_with_text.txt > pairs_null.tsv
cat pairs_true.tsv pairs_null.tsv > pairs_all.tsv

# C. Recogniser pass 1: decode every window on its own. Then align each whole transcript to its whole
#    recording, for the true and the null pairs, in three shards on CPU and in two variants. Variant S
#    (--star-turns) puts a wildcard token at every speaker-turn boundary, so that speech between turns
#    that nobody transcribed is absorbed there. Variant U is the plain alignment.
$P "$C/decode.py" --segments segments_p1.json --audio-dir audio16k --model "$MODEL" --out hyps_p1.jsonl --beams 5 --batch 8 --max-new-tokens 300
for k in 0 1 2; do
    $P "$C/ctc_align.py" transcript --pairs pairs_all.tsv --text-dir text --emis-dir emissions --out align --star-turns --device cpu --shard $k/3
    $P "$C/ctc_align.py" transcript --pairs pairs_all.tsv --text-dir text --emis-dir emissions --out align --device cpu --shard $k/3
done

# D. Recogniser words -> times: the pass-1 text of each window is aligned inside its own window.
$P "$C/ctc_align.py" hyps --hyps hyps_p1.jsonl --emis-dir emissions --out hypwords --device cuda

# E. Anchors: match the recogniser's words to the transcript and note, for each transcript word, whether
#    the time taken from the recogniser agrees with the forced alignment (variant S).
$P "$C/anchor.py" --text-dir text --hypwords-dir hypwords --align-dir align --hyps hyps_p1.jsonl --out anchors --variant S

# F. Candidate clips of 5-30 s, cut at pauses from the aligned transcript; then the segment list for
#    recogniser pass 2.
$P "$C/make_clips.py" --text-dir text --align-dir align --anchor-dir anchors --windows-dir windows --emis-dir emissions --out clips --variant S
$P "$C/make_segments.py" --candidates clips/candidates.json --out segments_p2.json

# G. Recogniser pass 2: decode exactly the candidate clips.
$P "$C/decode.py" --segments segments_p2.json --audio-dir audio16k --model "$MODEL" --out hyps_p2.jsonl --beams 5 --batch 8 --max-new-tokens 300

# H. Tiering: two-source tiers (alignment score and our recogniser), then the third source is added, then
#    the final merge, then the export of audio clips, manifests and checksums into export/.
$P "$C/tiering.py" --work . --out tiering
$P "$C/tiering3.py" --tiers tiering/tiers.private.json --third-src-dir "$G" --work . --out tiering3
$P "$C/merge_tiers.py" --tiers tiering3/tiers3.private.json --third-src-dir "$G" --qc "$QC" --out final
$P "$C/export_final.py" --final final/final_tiers.private.json --audio-dir audio16k --root export

# The script ends here. The 1,954-row Errington set used in the breadth-insert epoch (stage 1b, "arm E")
# was made from these tiers by a later refresh of the same procedure on our training machines; README.md §3
# (the Errington v3 row and its note) describes it.
