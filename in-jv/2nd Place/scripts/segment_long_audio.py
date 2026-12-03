# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Cut long recordings into clips of roughly 3 to 30 seconds, at pauses found by ffmpeg.

Step 2 of the tier80c chain (scripts/build_injv_tier.sh). tier80c is the set of CC-BY (Creative
Commons Attribution) YouTube segments whose two machine transcripts agree at 0.8 or more. Here the
long WAV files downloaded by yt_cc_harvest.py become short clips that the next step,
pseudo_label_local.py, can transcribe. The script is intended for open, external audio such as
that harvest.

Reads   every *.wav file below --audio-dir (searched recursively).
Writes  <out-dir>/clips/<source name>_<NNNN>.wav   16 kHz mono clips, numbered in time order
        <out-dir>/segments/<source name>.tsv       one row per clip of that source, no header
        <out-dir>/manifest.tsv                     all rows together: clip, duration, source
Prints  counts and hours only.

How the cuts are chosen: ffmpeg's silencedetect filter reports the pauses (quieter than -30 dB for
at least 0.4 s). A clip runs until the first pause that begins 20 s or more after its start, and is
cut in the middle of that pause. If no pause begins between 20 and 30 s, the last usable pause
before the 30 s mark is taken, and with no usable pause the clip is cut at exactly 30 s. Clips
shorter than 3 s are dropped. plan_segments() has the details.

Safe to re-run: a source that already has its segments/<source name>.tsv is skipped, and the
manifest is rebuilt from all per-source files every time.

Usage:
  python scripts/segment_long_audio.py --audio-dir <harvest dir> \
      --out-dir <segments dir> [--workers 8]

Requires ffmpeg and ffprobe on PATH.
"""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Matches the "silence_start: 12.3" and "silence_end: 15.6" lines that silencedetect writes to
# ffmpeg's log.
SILENCE_RE = re.compile(r"silence_(start|end): ([0-9.]+)")

# Clip lengths in seconds: the shortest clip that is kept, the point where a clip is cut when no
# pause was found, and the length from which the next pause ends the clip.
MIN_SEG, MAX_SEG, TARGET = 3.0, 30.0, 20.0


def detect_silences(path: Path) -> tuple[float, list[tuple[float, float]]]:
    """Return (duration, [(silence_start, silence_end), ...]) for one audio file, in seconds.

    ffprobe gives the duration (0 if it reports nothing, which leads to no clips). ffmpeg's
    silencedetect filter gives the pauses: quieter than -30 dB for at least 0.4 s.
    """
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    duration = float(probe.stdout.strip() or 0)

    # Decode the file once through silencedetect. Its findings arrive on stderr.
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-i", str(path), "-af",
         "silencedetect=noise=-30dB:d=0.4", "-f", "null", "-"],
        capture_output=True, text=True)
    events = SILENCE_RE.findall(proc.stderr)

    # Pair every silence_start with the silence_end that follows it.
    silences, start = [], None
    for kind, value in events:
        if kind == "start":
            start = float(value)
        elif kind == "end" and start is not None:
            silences.append((start, float(value)))
            start = None

    # A pause that is still open at the end of the file ends there.
    if start is not None:
        silences.append((start, duration))
    return duration, silences


def plan_segments(duration: float,
                  silences: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Choose the cut points for one file and return its clips as (start, end) pairs in seconds.

    The planner is greedy and works left to right. From the start of the current clip it cuts:
      * in the middle of the first pause that begins TARGET (20 s) or more ahead, provided that
        pause begins before MAX_SEG (30 s);
      * otherwise in the middle of the last pause that begins before MAX_SEG, provided that middle
        is more than MIN_SEG (3 s) ahead;
      * otherwise exactly MAX_SEG ahead, or at the end of the file if that comes first.
    A cut sits in the middle of its pause, so a clip can end after the MAX_SEG mark when that
    pause is long. Clips shorter than MIN_SEG are dropped, and so is a remainder shorter than
    MIN_SEG at the end of the file.
    """
    cuts = [0.0]
    cursor = 0.0  # start of the clip being planned
    idx = 0       # next pause to look at; it only moves forward
    while cursor < duration:
        limit = cursor + MAX_SEG
        goal = cursor + TARGET
        cut = None

        # Walk through the pauses that begin before the limit. Each usable one replaces the
        # candidate cut. Stop at the first pause that begins at or after the goal.
        while idx < len(silences) and silences[idx][0] < limit:
            s, e = silences[idx]
            mid = (s + e) / 2
            if mid > cursor + MIN_SEG:
                cut = mid
                if s >= goal:
                    idx += 1
                    break
            idx += 1

        # No usable pause: cut at the limit, or at the end of the file.
        if cut is None or cut <= cursor + MIN_SEG:
            cut = min(limit, duration)
        cuts.append(min(cut, duration))
        cursor = cuts[-1]

        # Stop when what is left is too short to make a clip.
        if duration - cursor < MIN_SEG:
            break
    segments = [(a, b) for a, b in zip(cuts, cuts[1:]) if b - a >= MIN_SEG]
    return segments


def process_file(job: tuple[str, str]) -> tuple[str, int, float]:
    """Segment one source file and return (source name, number of clips, seconds in those clips).

    `job` is (source path, output directory), both as strings. It is the item that main() hands to
    the worker pool.
    """
    src, out_dir = job
    path, out = Path(src), Path(out_dir)
    duration, silences = detect_silences(path)
    segments = plan_segments(duration, silences)

    # Cut every planned clip to a 16 kHz mono WAV. A clip file that already exists is kept as it
    # is. One row is recorded per planned clip: clip path, duration, source name.
    rows = []
    for i, (start, end) in enumerate(segments):
        name = f"{path.stem}_{i:04d}.wav"
        clip = out / "clips" / name
        if not clip.exists():
            subprocess.run(
                ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                 "-y", "-ss", f"{start:.2f}", "-to", f"{end:.2f}",
                 "-i", str(path), "-ac", "1", "-ar", "16000", str(clip)],
                capture_output=True)
        rows.append([str(clip), f"{end - start:.2f}", path.stem])

    # Write the per-source TSV. Its presence also marks this source as done for later runs.
    with open(out / "segments" / f"{path.stem}.tsv", "w", newline="",
              encoding="utf-8") as f:
        csv.writer(f, delimiter="\t").writerows(rows)
    return path.stem, len(rows), sum(b - a for a, b in segments)


def main() -> None:
    """Segment every new source under --audio-dir, then rebuild the combined manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    (args.out_dir / "clips").mkdir(parents=True, exist_ok=True)
    (args.out_dir / "segments").mkdir(parents=True, exist_ok=True)

    # Resume: a source whose per-source TSV exists was finished by an earlier run.
    sources = sorted(p for p in args.audio_dir.rglob("*.wav"))
    done = {p.stem for p in (args.out_dir / "segments").glob("*.tsv")}
    todo = [p for p in sources if p.stem not in done]
    print(f"{len(sources)} source files, {len(todo)} to segment "
          f"({len(done)} already done)", flush=True)

    # Segment the remaining sources in parallel, up to --workers files at a time.
    total_clips = total_h = 0.0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for stem, n, secs in pool.map(
                process_file, [(str(p), str(args.out_dir)) for p in todo]):
            total_clips += n
            total_h += secs / 3600

    # Rebuild the combined manifest from all per-file TSVs.
    manifest = args.out_dir / "manifest.tsv"
    all_rows = []
    for tsv in sorted((args.out_dir / "segments").glob("*.tsv")):
        with open(tsv, newline="", encoding="utf-8") as f:
            all_rows.extend(list(csv.reader(f, delimiter="\t")))
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["clip", "duration", "source"])
        writer.writerows(all_rows)
    hours = sum(float(r[1]) for r in all_rows) / 3600
    print(f"New: {int(total_clips)} clips / {total_h:.1f} h. "
          f"Manifest total: {len(all_rows)} clips / {hours:.1f} h -> {manifest}")


if __name__ == "__main__":
    main()
