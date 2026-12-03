# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Build the clip<TAB>text manifests for the open read-speech corpora: FLEURS and LibriVox-Indonesia.

One run writes three training manifests: FLEURS Javanese (jv_id), FLEURS Indonesian (id_id) and
LibriVox-Indonesia, the train split of each. If asked, it also draws a seeded random subsample
from an OpenSLR 35 manifest made by prepare_slr35.py.

Reads:
  --fleurs-root      <root>/data/<config>/train.tsv and the audio in <root>/extracted/<config>/train/
  --librivox-root    <root>/data/metadata_train.csv and the audio in <root>/extracted/librivox-indonesia/
  --slr35-manifest   optional: a clip<TAB>text manifest to subsample
  The README (section 3) gives the download and extraction commands that produce this layout.

Writes, in --out-dir:
  fleurs_jv_train.tsv, fleurs_id_train.tsv, librivox_train.tsv
  slr35_<N>k.tsv     only with --slr35-manifest; N is --slr35-sample // 1000

Run:
  python scripts/prepare_open_manifests.py \
      --fleurs-root /path/to/fleurs --librivox-root /path/to/librivox-indonesia --out-dir work \
      [--slr35-manifest work/slr35_manifest.tsv --slr35-sample 40000 --seed 42]

Good to know:
  * Clip paths are built from the two roots exactly as given, so pass absolute roots: the trainer
    (training/finetune_whisper.py) resolves relative clip paths against its --clips-root.
  * FLEURS TSVs have no header. Their columns are id, filename, raw_transcription, transcription,
    chars, num_samples, gender; we take raw_transcription, which is cased and punctuated like the
    development-set references.
  * A row is kept only if its audio file exists and its text is not empty.
  * The OpenSLR 35 subsample is optional; OpenSLR 35 is not part of the training data of
    submission id-3228 (README, section 3).
  * Only aggregate counts are printed.
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path


def write_manifest(path: Path, rows: list[tuple[str, str]]) -> None:
    """Write (clip, text) rows as a TSV manifest with a header line, and print the row count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["clip", "text"])
        writer.writerows(rows)
    print(f"{path}: {len(rows)} rows")


# Longest FLEURS transcription we accept, in characters. A handful of FLEURS rows carry corrupted
# transcriptions many kilobytes long (the longest in jv_id train has 77,904 characters), far more
# than Whisper's 448-token label limit can hold. 800 characters leaves room for any ≤ 30 s clip.
MAX_TEXT_CHARS = 800


def fleurs_split(root: Path, config: str, split: str) -> list[tuple[str, str]]:
    """Collect (WAV path, raw transcription) rows for one FLEURS config and split.

    Rows with fewer than three columns are ignored, and transcriptions over MAX_TEXT_CHARS are
    dropped. Of the rest, a row is kept if its WAV exists and its text is not empty; the others
    are counted together as "without audio". The counts are printed when anything was left out.
    """
    tsv = root / "data" / config / f"{split}.tsv"
    audio_dir = root / "extracted" / config / split
    rows, missing, oversized = [], 0, 0
    with open(tsv, newline="", encoding="utf-8") as f:
        for rec in csv.reader(f, delimiter="\t"):
            if len(rec) < 3:
                continue
            # rec[1] is the file name, rec[2] the raw transcription.
            wav = audio_dir / rec[1]
            text = rec[2].strip()
            if len(text) > MAX_TEXT_CHARS:
                oversized += 1
                continue
            if wav.exists() and text:
                rows.append((str(wav), text))
            else:
                missing += 1
    if missing or oversized:
        print(f"  (fleurs {config}/{split}: {missing} rows without audio, "
              f"{oversized} oversized transcriptions dropped)")
    return rows


def librivox_split(root: Path, split: str) -> list[tuple[str, str]]:
    """Collect (audio path, sentence) rows for one LibriVox-Indonesia split.

    The metadata CSV has a header; its `path` column is relative to extracted/librivox-indonesia.
    Rows without an audio file or without text are counted and reported as "without audio".
    """
    meta = root / "data" / f"metadata_{split}.csv"
    audio_root = root / "extracted" / "librivox-indonesia"
    rows, missing = [], 0
    with open(meta, newline="", encoding="utf-8") as f:
        for rec in csv.DictReader(f):
            path = audio_root / rec["path"]
            text = (rec.get("sentence") or "").strip()
            if path.exists() and text:
                rows.append((str(path), text))
            else:
                missing += 1
    if missing:
        print(f"  (librivox {split}: {missing} rows without audio)")
    return rows


def main() -> None:
    """Write the FLEURS and LibriVox manifests and, if asked, the OpenSLR 35 subsample."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fleurs-root", type=Path, required=True)
    parser.add_argument("--librivox-root", type=Path, required=True)
    parser.add_argument("--slr35-manifest", type=Path, default=None)
    parser.add_argument("--slr35-sample", type=int, default=40000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    # FLEURS: one manifest per language. The file name uses the first part of the config name
    # (jv_id -> fleurs_jv_train.tsv, id_id -> fleurs_id_train.tsv).
    for config in ("jv_id", "id_id"):
        rows = fleurs_split(args.fleurs_root, config, "train")
        write_manifest(args.out_dir / f"fleurs_{config.split('_')[0]}_train.tsv", rows)

    # LibriVox-Indonesia, train split.
    rows = librivox_split(args.librivox_root, "train")
    write_manifest(args.out_dir / "librivox_train.tsv", rows)

    # Optional: a random subsample of an existing OpenSLR 35 manifest. The header line is
    # skipped, and seeding the generator makes the draw repeatable. If the manifest has fewer
    # rows than --slr35-sample, all of them are taken. The file name follows the requested size
    # (40000 -> slr35_40k.tsv).
    if args.slr35_manifest:
        with open(args.slr35_manifest, newline="", encoding="utf-8") as f:
            reader = csv.reader(f, delimiter="\t")
            next(reader)
            all_rows = [(r[0], r[1]) for r in reader if len(r) >= 2]
        random.seed(args.seed)
        sample = random.sample(all_rows, min(args.slr35_sample, len(all_rows)))
        write_manifest(
            args.out_dir / f"slr35_{args.slr35_sample // 1000}k.tsv", sample)


if __name__ == "__main__":
    main()
