#!/usr/bin/env python
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Assign transcript document 10 to the two recordings it belongs to, and rebuild their transcripts.

Documents are numbered in file-name order by clean_transcripts.py ("DOCX n"). DOCX 10, the transcript of tape
side 4A, is left unmapped by that script. Its text runs across two digitised recordings: the first 1,613
tokens are the second half of recording 5 (END03-A, after the tape-3B text), and the rest is the first
~13 minutes of recording 7 (END04-A, before the tape-4B text). This script applies that split:

    rec05 = DOCX 9 (all) + DOCX 10 tokens [0, SPLIT)
    rec07 = DOCX 10 tokens [SPLIT, end) + DOCX 11 (all)

The split point was located from the output of the recogniser (our fine-tuned Whisper-large-v3 model, which
decode.py runs), by 3-gram and anchor matching. A short note of that evidence is stored with the change.

Reads:   docNN.tokens.json and cleaning_stats.json in TEXT_DIR, the output folder of clean_transcripts.py.
Writes:  rec05.transcript.json and rec07.transcript.json (replaced) and cleaning_stats.json (updated),
         all in TEXT_DIR.
Run:     python3 apply_mapping_fix.py TEXT_DIR [SPLIT]
         SPLIT is the token index at which DOCX 10 is divided; it defaults to 1613.
         run_alignment.sh calls this script right after clean_transcripts.py.

Prints word counts and document numbers only.
"""
import json, os, sys

# Command line: the text folder, and optionally the split point.
T = sys.argv[1]
SPLIT = int(sys.argv[2]) if len(sys.argv) > 2 else 1613

# The tokens of document d, as written by clean_transcripts.py.
doc = lambda d: json.load(open(os.path.join(T, f"doc{d:02d}.tokens.json")))["tokens"]


def build(ri, parts):
    """Write the transcript of recording `ri` and return its number of word tokens.

    `parts` is a list of (document, first token, end token) slices, joined in order. Speaker-turn indices are
    renumbered so that each slice carries on where the previous one stopped, and every token is tagged with
    the document it came from. Markers of unintelligible stretches are not counted as words.
    """
    toks, off = [], 0
    for d, a, b in parts:
        src = doc(d)[a:b]
        base = src[0]["t"] if src else 0
        for t in src:
            t2 = dict(t)
            t2["t"] = t["t"] - base + off
            t2["doc"] = d
            toks.append(t2)
        off = (toks[-1]["t"] + 1) if toks else off
    json.dump(
        {"rec_index": ri,
         "docx_indices": [p[0] for p in parts],
         "docx_token_ranges": [[p[0], p[1], p[2]] for p in parts],
         "tokens": toks},
        open(os.path.join(T, f"rec{ri:02d}.transcript.json"), "w"),
        ensure_ascii=False)
    return sum(1 for t in toks if not t.get("unk"))


# Rebuild the two recordings on either side of the split.
n10 = len(doc(10))
w5 = build(5, [(9, 0, len(doc(9))), (10, 0, SPLIT)])
w7 = build(7, [(10, SPLIT, n10), (11, 0, len(doc(11)))])

# Record the change in cleaning_stats.json: both recordings now list DOCX 10, DOCX 10 leaves the list of
# unmapped documents, and a dated entry describes the split. The "evidence" text in that entry is a fixed
# note; it is not computed here.
st = json.load(open(os.path.join(T, "cleaning_stats.json")))
st["recording_to_docx_indices"]["5"] = [9, 10]
st["recording_to_docx_indices"]["7"] = [10, 11]
st["docx_not_mapped_to_audio"] = [d for d in st["docx_not_mapped_to_audio"] if d != 10]
st["mapping_repair_20260929"] = {
    "docx": 10,
    "split_token": SPLIT,
    "rec05": "DOCX 9 (all) + DOCX 10 tokens [0,%d)" % SPLIT,
    "rec07": "DOCX 10 tokens [%d,%d) + DOCX 11 (all)" % (SPLIT, n10),
    "evidence": "recogniser 3-gram time profile + anchor matching: 783 DOCX-10 tokens matched in rec05 (minutes ~15-29), 823 in rec07 (minutes ~0-13), none on the wrong side of the split"}
json.dump(st, open(os.path.join(T, "cleaning_stats.json"), "w"), indent=1)

print(f"rec05 words {w5}, rec07 words {w7}; DOCX 10 now used; unmapped DOCX: {st['docx_not_mapped_to_audio']}")
