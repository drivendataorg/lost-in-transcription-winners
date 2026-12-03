# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Build ground_truth.csv from the development set, for use with the organizers' score.py.

This is an evaluation helper, not a training step. It copies the file name and the reference
transcript of every development clip from metadata.tsv into the CSV that the scoring script takes.

Reads:
  <dev-dir>/metadata.tsv   needs the columns audio_filename and transcript
  <dev-dir>/clips/         only looked at to count the clips that are missing on disk

Writes:
  <dev-dir>/ground_truth.csv, or the file given with --out
  (columns audio_filename, transcript; one row per metadata row)

Run:
  python scripts/make_dev_ground_truth.py --dev-dir /path/to/indonesian_dev [--out /path/to/out.csv]

Good to know:
  Only aggregate statistics are printed (rows, missing clips, language counts, number of speakers
  and conversations), never transcript text.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path


def main() -> None:
    """Write the reference CSV and print a few aggregate counts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-dir", type=Path, required=True,
                        help="Directory containing metadata.tsv and clips/")
    parser.add_argument("--out", type=Path, default=None,
                        help="Output CSV (default: <dev-dir>/ground_truth.csv)")
    args = parser.parse_args()

    meta_path = args.dev_dir / "metadata.tsv"
    out_path = args.out or (args.dev_dir / "ground_truth.csv")

    # Load the metadata and make sure the two columns we need are there.
    with open(meta_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    required = {"audio_filename", "transcript"}
    missing = required - set(rows[0].keys())
    if missing:
        raise SystemExit(f"metadata.tsv is missing columns: {sorted(missing)}; "
                         f"found: {sorted(rows[0].keys())}")

    # Count the clips that the metadata lists but that are not on disk. This is only reported;
    # their rows are still written.
    clips_dir = args.dev_dir / "clips"
    absent = sum(1 for r in rows if not (clips_dir / r["audio_filename"]).exists())

    # Write the reference CSV: file name and transcript, exactly as the metadata gives them.
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["audio_filename", "transcript"])
        for r in rows:
            writer.writerow([r["audio_filename"], r["transcript"]])

    # Print aggregate statistics only, no content. A metadata column that is absent counts as "?".
    by_language = Counter(r.get("language", "?") for r in rows)
    by_speaker = Counter(r.get("speaker", "?") for r in rows)
    by_convo = Counter(r.get("convo_id", "?") for r in rows)
    print(f"Wrote {len(rows)} rows to {out_path}")
    print(f"Clips missing on disk: {absent}")
    print(f"Language counts: {dict(by_language)}")
    print(f"Speakers: {len(by_speaker)}; conversations: {len(by_convo)}")


if __name__ == "__main__":
    main()
