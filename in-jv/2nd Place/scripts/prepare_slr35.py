# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Build a clip<TAB>text manifest from an extracted OpenSLR 35 tree (Large Javanese ASR corpus).

OpenSLR 35 ships as 16 zip files of FLAC audio with utt_spk_text.tsv transcript tables. Extract
them under one folder; this script then pairs every transcript row with its FLAC file and writes
the manifest format that the trainer (training/finetune_whisper.py) reads. No audio is converted:
the files are 16 kHz mono FLAC, which librosa reads as they are.

Reads:
  --root   the extraction folder, with one or more utt_spk_text.tsv files and the audio as
           data/*/<utt_id>.flac somewhere below it

Writes:
  --out    TSV with the columns clip (absolute FLAC path) and text

Run:
  python scripts/prepare_slr35.py --root /path/to/slr35 --out work/slr35_manifest.tsv

Good to know:
  * The OpenSLR 41 manifest follows the same clip<TAB>text convention (README, section 3).
  * OpenSLR 35 is not part of the training data of submission id-3228 (same section).
    prepare_open_manifests.py can draw an optional random subsample from this manifest.
  * Only counts are printed.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> None:
    """Index the FLAC files, pair them with the transcript rows and write the manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    # Index every FLAC file under the root by utterance id (the file name without its extension).
    audio_index: dict[str, Path] = {}
    for flac in args.root.rglob("*.flac"):
        audio_index[flac.stem] = flac
    print(f"Indexed {len(audio_index)} FLAC files")

    tsv_files = sorted(args.root.rglob("utt_spk_text.tsv"))
    if not tsv_files:
        raise SystemExit(f"No utt_spk_text.tsv found under {args.root}")

    # Read the transcript tables. They are read without a header row; the columns are utterance
    # id, speaker and text. Rows whose audio is not on disk are counted, and rows with empty text
    # are skipped.
    rows: list[tuple[str, str]] = []
    missing = 0
    for tsv in tsv_files:
        with open(tsv, newline="", encoding="utf-8") as f:
            for record in csv.reader(f, delimiter="\t"):
                if len(record) < 3:
                    continue
                utt_id, _speaker, text = record[0], record[1], record[2]
                path = audio_index.get(utt_id)
                if path is None:
                    missing += 1
                    continue
                text = text.strip()
                if text:
                    rows.append((str(path.resolve()), text))

    # Write the manifest and report the totals.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["clip", "text"])
        writer.writerows(rows)
    print(f"Wrote {len(rows)} utterances to {args.out} "
          f"({missing} transcript rows had no audio on disk)")


if __name__ == "__main__":
    main()
