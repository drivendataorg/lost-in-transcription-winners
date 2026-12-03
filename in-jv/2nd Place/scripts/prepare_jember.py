# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Cut the Jember Javanese Spontaneous Speech Corpus into utterance-level training clips.

The corpus ships about 208 session-long MP3s (mono, 44.1 kHz) and TSV rows that give, for each
utterance, an audio file reference, start and end timestamps (H:MM:SS) and a transcript. This script
cuts the utterances out of their sessions with ffmpeg and writes the unfiltered Jember manifest. The next
step, label_audit.py, filters that manifest into jember_clean.tsv, which the training recipes
(README, section 4) use.

Reads:
  --sessions-dir   folder with the session MP3s
  --tsv            one or more corpus TSV files. The exact header spelling is not documented, so
                   the columns are found by keyword (see find_column).

Writes:
  <out-dir>/clips/<session>_<index>.wav   one 16 kHz mono WAV per utterance
  <out-dir>/manifest.tsv                  columns: clip, text, session, start, end

Run (ffmpeg must be on the PATH):
  python scripts/prepare_jember.py --sessions-dir /path/to/audio \
      --tsv /path/to/*.tsv --out-dir work/jember_clips [--pad 0.15]

Good to know:
  * The timestamps are whole seconds, so each clip gets --pad seconds of extra audio on both sides
    (default 0.15). The manifest's start and end columns are these padded cut points, in seconds.
  * The clip column holds bare file names; give <out-dir>/clips to the trainer
    (training/finetune_whisper.py) as --clips-root.
  * Clips already on disk are kept and not cut again.
  * --dry-run skips the audio cutting but still writes the manifest.
  * Only aggregate statistics are printed, never transcript text.
"""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
from pathlib import Path


def find_column(fieldnames: list[str], *keywords: str) -> str | None:
    """Return the first column whose lower-cased name contains a keyword, or None.

    Keywords are tried in the order given, so earlier keywords take priority.
    """
    for keyword in keywords:
        for name in fieldnames:
            if keyword in name.lower():
                return name
    return None


def parse_timestamp(value: str) -> float:
    """Convert H:MM:SS(.fff), MM:SS or plain seconds to seconds. Raises ValueError otherwise."""
    value = value.strip()
    if re.fullmatch(r"\d+(\.\d+)?", value):
        return float(value)
    parts = value.split(":")
    if not 2 <= len(parts) <= 3:
        raise ValueError(f"Unrecognized timestamp: {value!r}")
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60 + float(part)
    return seconds


def resolve_session(sessions_dir: Path, reference: str) -> Path | None:
    """Find the session MP3 that a TSV audio reference points to.

    Tries the reference as written, then with ".mp3" added. Failing that, it looks for MP3s whose
    name contains the reference's stem and accepts the match only if there is exactly one.
    Returns None when nothing matches unambiguously.
    """
    reference = reference.strip()
    candidates = [reference, f"{reference}.mp3"]
    for candidate in candidates:
        path = sessions_dir / candidate
        if path.exists():
            return path
    stem = Path(reference).stem
    matches = sorted(sessions_dir.glob(f"*{stem}*.mp3"))
    return matches[0] if len(matches) == 1 else None


def cut_clip(session: Path, start: float, end: float, out_path: Path,
             sample_rate: int) -> bool:
    """Cut the span from start to end (in seconds) out of a session and save it as mono audio.

    ffmpeg does the seeking, down-mixing and resampling. Returns True if it exits without error.
    """
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", str(session),
        "-ac", "1", "-ar", str(sample_rate), str(out_path),
    ]
    return subprocess.run(cmd, capture_output=True).returncode == 0


def main() -> None:
    """Read the corpus TSVs, cut one clip per usable row, then write the manifest and a summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions-dir", type=Path, required=True)
    parser.add_argument("--tsv", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--pad", type=float, default=0.15,
                        help="Seconds of padding on each side (timestamps are "
                             "second-granular); clamped at clip boundaries")
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--min-duration", type=float, default=0.3)
    parser.add_argument("--dry-run", action="store_true",
                        help="Parse and report without cutting audio")
    args = parser.parse_args()

    # Step 1: read every TSV. The four columns we need (audio reference, start, end, text) are
    # identified per file, by keyword; the run stops with a message if one of them is not found.
    rows: list[dict] = []
    for tsv_path in args.tsv:
        with open(tsv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            fields = list(reader.fieldnames or [])
            audio_col = find_column(fields, "audio", "file", "session")
            start_col = find_column(fields, "start")
            end_col = find_column(fields, "end")
            text_col = find_column(fields, "text", "transcript")
            if not all([audio_col, start_col, end_col, text_col]):
                raise SystemExit(
                    f"{tsv_path}: could not identify columns. Found headers: {fields}. "
                    f"Matched audio={audio_col} start={start_col} "
                    f"end={end_col} text={text_col}"
                )
            for r in reader:
                rows.append({
                    "audio": r[audio_col], "start": r[start_col],
                    "end": r[end_col], "text": r[text_col],
                })

    print(f"Parsed {len(rows)} utterance rows from {len(args.tsv)} TSV file(s)")

    # Step 2: set up the output folder and the counters. `stats` counts the kept rows ("ok") and
    # each reason for skipping a row; `counters` holds the next clip index of every session.
    clips_dir = args.out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[list] = []
    stats = {"missing_session": 0, "bad_timestamp": 0, "too_short": 0,
             "ffmpeg_failed": 0, "empty_text": 0, "ok": 0}
    total_duration = 0.0
    counters: dict[str, int] = {}

    # Step 3: go through the rows in file order and cut one clip per usable row.
    for row in rows:
        # A row is skipped, and the reason counted, if it has no text, no matching session file,
        # an unreadable timestamp, or a padded length below --min-duration. The padding is added
        # here; the padded start never goes below 0.
        text = (row["text"] or "").strip()
        if not text:
            stats["empty_text"] += 1
            continue
        session = resolve_session(args.sessions_dir, row["audio"])
        if session is None:
            stats["missing_session"] += 1
            continue
        try:
            start = max(0.0, parse_timestamp(row["start"]) - args.pad)
            end = parse_timestamp(row["end"]) + args.pad
        except ValueError:
            stats["bad_timestamp"] += 1
            continue
        if end - start < args.min_duration:
            stats["too_short"] += 1
            continue

        # Name the clip <session>_<4-digit index>. The index counts the rows of this session
        # that got this far, starting at 0.
        index = counters.get(session.stem, 0)
        counters[session.stem] = index + 1
        clip_name = f"{session.stem}_{index:04d}.wav"
        clip_path = clips_dir / clip_name

        # Cut the audio, unless this is a dry run or the clip is already on disk. If ffmpeg
        # fails, the row is counted as such and left out of the manifest.
        if not args.dry_run:
            if not clip_path.exists() and not cut_clip(
                session, start, end, clip_path, args.sample_rate
            ):
                stats["ffmpeg_failed"] += 1
                continue

        # Record the row. The audio total is added up from the cut points, not measured.
        stats["ok"] += 1
        total_duration += end - start
        manifest_rows.append(
            [clip_name, text, session.stem, f"{start:.3f}", f"{end:.3f}"]
        )
        if stats["ok"] % 500 == 0:
            print(f"  ...{stats['ok']} clips done")

    # Step 4: write the manifest, then print the totals and the skip counts.
    manifest_path = args.out_dir / "manifest.tsv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["clip", "text", "session", "start", "end"])
        writer.writerows(manifest_rows)

    print(f"Sessions used: {len(counters)}; clips: {stats['ok']}; "
          f"total audio: {total_duration / 3600:.2f} h")
    print(f"Skips: { {k: v for k, v in stats.items() if k != 'ok'} }")
    print(f"Manifest: {manifest_path}")
    if args.dry_run:
        print("(dry run: no audio was cut)")


if __name__ == "__main__":
    main()
