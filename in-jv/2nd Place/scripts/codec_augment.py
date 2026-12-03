# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Random codec augmentation: pass training clips through lossy voice-channel codecs.

What it is for:
    The development and test audio are voice notes. This script gives training clips a similar sound. Each
    manifest row either stays as it is (with probability --keep-clean) or is sent through one randomly
    chosen codec chain (Opus at 12, 16 or 24 kbps, MP3 at 16 or 24 kbps, AMR-NB at 7.95 kbps, or GSM) and
    decoded back to a mono WAV (16 kHz by default). If ffmpeg fails on a clip, that row keeps its original
    audio.

    This is an earlier augmenter. It was not used for submission id-3228. The channel copies of that
    pipeline use one fixed setting instead (Opus at 24 kbps); see scripts/opus_channel_copy.py.

What it reads:
    --manifest: a tab-separated manifest with a clip column (`clip`, `path` or `audio_filename`) and a text
    column (`text`, `transcript` or `sentence`).
    --clips-root (optional): the folder that relative clip paths are joined to.

What it writes:
    OUT_DIR/clips/<six-digit row index>_<chain>.wav: the augmented clips. Rows are counted from 0.
    OUT_DIR/manifest.tsv: one row per input row, in the same order, with the columns `clip`, `text` and
    `codec`. `codec` is the chain name, or `clean` for a row that keeps its original clip.
    It prints the encoders it found and the chains in use, a progress line every 2,000 rows, and at the end
    the number of rows, the number of rows where ffmpeg failed and the count per codec.

How to run it (ffmpeg must be on the PATH; a chain is used only if the local ffmpeg has its encoder):
    python scripts/codec_augment.py --manifest IN_MANIFEST.tsv --out-dir OUT_DIR \
        [--clips-root DIR] [--keep-clean 0.35] [--sample-rate 16000] [--workers 12] [--seed 42]
"""

from __future__ import annotations

import argparse
import csv
import random
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# The codec chains a row can be sent through: (name, ffmpeg encode options, container suffix).
# The Opus and MP3 chains encode at 16 kHz and 12 to 24 kbps. The AMR-NB and GSM chains encode at 8 kHz,
# which gives telephone-band audio once it is decoded back to --sample-rate.
CODEC_CHAINS = [
    ("opus12", ["-c:a", "libopus", "-b:a", "12k", "-ar", "16000"], ".ogg"),
    ("opus16", ["-c:a", "libopus", "-b:a", "16k", "-ar", "16000"], ".ogg"),
    ("opus24", ["-c:a", "libopus", "-b:a", "24k", "-ar", "16000"], ".ogg"),
    ("mp3_16", ["-c:a", "libmp3lame", "-b:a", "16k", "-ar", "16000"], ".mp3"),
    ("mp3_24", ["-c:a", "libmp3lame", "-b:a", "24k", "-ar", "16000"], ".mp3"),
    ("amr795", ["-c:a", "libopencore_amrnb", "-b:a", "7.95k", "-ar", "8000"], ".amr"),
    ("gsm", ["-c:a", "libgsm", "-ar", "8000"], ".gsm"),
]


def available_encoders() -> set[str]:
    """Return which of the four encoders used by the chains appear in the output of `ffmpeg -encoders`."""
    out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"],
                         capture_output=True, text=True).stdout
    return {name for name in ("libopus", "libmp3lame",
                              "libopencore_amrnb", "libgsm") if name in out}


def process_row(task) -> tuple[str, str, str, bool]:
    """Augment one row and return (clip path, text, codec label, ok).

    `task` is (source clip, text, chain name, encode options, container suffix, output path, sample rate).
    A row planned as "clean" passes through untouched. If ffmpeg fails at either step, the row falls back
    to its original clip with the label "clean" and ok=False, so no row is lost.
    """
    src, text, name, enc_args, suffix, out_path, sample_rate = task
    if name == "clean":
        return (src, text, "clean", True)

    # An output that already exists is reused, so a second run only does the missing work.
    out = Path(out_path)
    if out.exists():
        return (str(out), text, name, True)

    # Encode with the chosen codec into a temporary file, then decode that file back to a mono WAV at the
    # requested sample rate. The temporary file is removed when the block ends.
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        enc = subprocess.run(
            ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
             "-y", "-i", src, *enc_args, tmp.name], capture_output=True)
        if enc.returncode != 0:
            return (src, text, "clean", False)
        dec = subprocess.run(
            ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
             "-y", "-i", tmp.name, "-ac", "1", "-ar", str(sample_rate),
             str(out)], capture_output=True)
        if dec.returncode != 0:
            return (src, text, "clean", False)
    return (str(out), text, name, True)


def main() -> None:
    """Plan a codec for every row, run the encodes in parallel, then write the new manifest."""
    # The header of this file doubles as the --help text.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="TSV with clip/text columns (paths absolute, "
                             "or pass --clips-root)")
    parser.add_argument("--clips-root", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--keep-clean", type=float, default=0.35,
                        help="Fraction of rows left unaugmented")
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Keep only the chains whose encoder (the name after "-c:a") this ffmpeg build offers.
    have = available_encoders()
    chains = [c for c in CODEC_CHAINS if c[1][c[1].index("-c:a") + 1] in have]
    if not chains:
        sys.exit("No usable ffmpeg encoders found (need libopus/libmp3lame/"
                 "libopencore_amrnb/libgsm).")
    print(f"Encoders available: {sorted(have)}; "
          f"chains in rotation: {[c[0] for c in chains]}")

    # Read the manifest. A few common column names are accepted, and a relative clip path is joined to
    # --clips-root when that option is given.
    with open(args.manifest, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        fields = reader.fieldnames or []
        clip_col = next(c for c in ("clip", "path", "audio_filename") if c in fields)
        text_col = next(c for c in ("text", "transcript", "sentence") if c in fields)
        rows = []
        for r in reader:
            clip = Path(r[clip_col])
            if not clip.is_absolute() and args.clips_root:
                clip = args.clips_root / clip
            rows.append((str(clip), r[text_col]))

    # Plan the whole run up front with one seeded random generator. A row stays clean with probability
    # --keep-clean; otherwise it gets one of the available chains, drawn uniformly. The plan therefore
    # depends only on the seed, the row order, --keep-clean and the set of available chains.
    rng = random.Random(args.seed)
    clips_dir = args.out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    tasks = []
    for i, (src, text) in enumerate(rows):
        if rng.random() < args.keep_clean:
            tasks.append((src, text, "clean", None, None, None,
                          args.sample_rate))
        else:
            name, enc_args, suffix = chains[rng.randrange(len(chains))]
            out_path = clips_dir / f"{i:06d}_{name}.wav"
            tasks.append((src, text, name, enc_args, suffix, str(out_path),
                          args.sample_rate))

    # Run the plan in a pool of worker processes. Results come back in input order; rows that fell back to
    # their original clip are counted.
    results = []
    failures = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for j, row in enumerate(pool.map(process_row, tasks, chunksize=32)):
            results.append(row)
            if not row[3]:
                failures += 1
            if (j + 1) % 2000 == 0:
                print(f"  ...{j + 1}/{len(tasks)} processed")

    # Write the output manifest (one row per input row, with its codec label) and count the labels.
    out_manifest = args.out_dir / "manifest.tsv"
    counts: dict[str, int] = {}
    with open(out_manifest, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["clip", "text", "codec"])
        for clip, text, codec, _ok in results:
            counts[codec] = counts.get(codec, 0) + 1
            writer.writerow([clip, text, codec])

    print(f"Wrote {len(results)} rows to {out_manifest} "
          f"({failures} encode failures fell back to clean)")
    print(f"Codec distribution: {counts}")


if __name__ == "__main__":
    main()
