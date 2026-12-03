#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Write the training manifest for the competition's development set.

The development set comes as a metadata.tsv plus a clips/ folder. This script turns the metadata
into the clip<TAB>text manifest that the trainer (training/finetune_whisper.py) reads. The training
recipes (README, section 4) list that manifest three times.

Reads:
  DEV_DIR/metadata.tsv   uses the columns audio_filename and transcript

Writes:
  OUT_TSV   a clip<TAB>text header, then one row per metadata row:
            clip = the absolute path DEV_DIR/clips/<audio_filename> (the MP3 as distributed)
            text = the transcript column, unchanged

Run:
  python scripts/make_dev_train_manifest.py DEV_DIR OUT_TSV
  for example: python scripts/make_dev_train_manifest.py /path/to/dev_set work/dev_train/manifest.tsv

Good to know:
  * The development set has 372 rows; the trainer later drops the 37 that are longer than 30 s.
  * Only the row count is printed.
  * Run on the folder we trained from, it reproduces our training manifest byte for byte
    (sha256 a0c1bbe2...; see the comment at the writer below).
"""

import csv, sys
from pathlib import Path

# The two arguments: the development-set folder (made absolute) and the manifest to write.
dev, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
out.parent.mkdir(parents=True, exist_ok=True)

rows = list(csv.DictReader(open(dev / 'metadata.tsv', encoding='utf-8'), delimiter='\t'))

# Write the header and one row per clip. csv.writer ends lines with CRLF by default, and the
# manifest used in training has the same line endings (sha256 a0c1bbe2..., recorded for the
# source "dev" in pipelines/stage1_curriculum/STAGE1_C2_MANIFESTS.json). Clip paths are absolute,
# so the bytes of the file, and with them its hash, also depend on where DEV_DIR is.
with open(out, 'w', encoding='utf-8', newline='') as f:
    w = csv.writer(f, delimiter='\t')
    w.writerow(['clip', 'text'])
    w.writerows([str(dev / 'clips' / r['audio_filename']), r['transcript']] for r in rows)

print({'rows': len(rows)})
