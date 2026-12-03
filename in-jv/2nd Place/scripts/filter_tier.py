#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Safety filter of the harvest tier: keep a voted pseudo-label only if it is short enough for its clip.

Step 5, the last one, of the tier80c chain (scripts/build_injv_tier.sh). tier80c is the set of
CC-BY (Creative Commons Attribution) YouTube segments whose two pseudo-labels (machine
transcripts) agree at 0.8 or more. A row of the voted label file is kept when
  * its text is not empty and its agreement is at least --min-agree (default 0.8),
  * its text has at most 200 Whisper tokens, and
  * its text has at most 3 x duration + 2 words, that is 3 words per second with a 2-word allowance.

Why the last two limits: both labelling models sometimes loop the same phrase. Such rows agree with
each other, so the agreement threshold alone lets them through. The two limits remove them.

On our harvest the filter turned the 1,047 rows at agreement >= 0.8 into the 981-row tier80c.
Re-running pl_arbitrate.py now on the same two label files gives 1,042 -> 976 rows, because the
normaliser the vote applies (training/text_norm.py, which mirrors the organisers' scoring script)
was revised after 13 September. The exact tier80c row list is pipelines/data_prep/tier80c_segments.tsv.

Reads   VOTED.tsv             output of pl_arbitrate.py (clip, text, agree, spans)
        SEGMENT_MANIFEST.tsv  manifest of segment_long_audio.py (clip, duration, source)
Writes  OUT.tsv               training manifest with the columns clip and text
Prints  one line of aggregates: rows at the agreement threshold, rows kept, hours kept.

Usage: filter_tier.py VOTED.tsv SEGMENT_MANIFEST.tsv OUT.tsv [--min-agree 0.8]
The three paths come first, in this order.
"""
import csv, sys
from transformers import WhisperTokenizer

# Command line: three paths, then the optional agreement threshold.
voted, segs, out = sys.argv[1:4]
thr = float(sys.argv[sys.argv.index('--min-agree') + 1]) if '--min-agree' in sys.argv else 0.8

# Tokenizer of the base model with the Javanese / transcribe prefix. The token count below is the
# length of its input_ids, so the special tokens it adds are counted too.
tok = WhisperTokenizer.from_pretrained('openai/whisper-large-v3')
tok.set_prefix_tokens(language='javanese', task='transcribe')

# Clip durations in seconds, from the segment manifest.
dur = {
    r['clip']: float(r['duration'])
    for r in csv.DictReader(open(segs, encoding='utf-8'), delimiter='\t')
}

# First cut: voted rows with a non-empty text and agreement at or above the threshold.
rows = [
    r for r in csv.DictReader(open(voted, encoding='utf-8'), delimiter='\t')
    if r['text'] and float(r['agree']) >= thr
]

# Second cut: at most 200 tokens, and at most 3 words per second of audio plus 2.
keep = [
    r for r in rows
    if len(tok(r['text']).input_ids) <= 200 and len(r['text'].split()) <= 3 * dur[r['clip']] + 2
]

# Write the tier as a plain clip<TAB>text training manifest.
with open(out, 'w', encoding='utf-8', newline='') as f:
    w = csv.writer(f, delimiter='\t', lineterminator='\n')
    w.writerow(['clip', 'text'])
    w.writerows([r['clip'], r['text']] for r in keep)

# Aggregates only: rows at the agreement threshold, rows kept, and hours kept.
print({
    'agree_ge_thr': len(rows),
    'kept': len(keep),
    'hours': round(sum(dur[r['clip']] for r in keep) / 3600, 2)
})
