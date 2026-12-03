# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Harvest Creative Commons YouTube audio, with a licence check for every video (uses yt-dlp).

Step 1 of the tier80c chain. tier80c is the set of CC-BY (Creative Commons Attribution) YouTube
segments whose two machine transcripts agree at 0.8 or more; it is used in training.
scripts/build_injv_tier.sh lists the whole chain and runs the steps that follow the download.

The flow has three parts:
  1. discover   collect candidate video ids, from a search or from a channel
  2. verify     look up the licence of each video and keep the answer as evidence
  3. download   fetch the audio of the ids that passed

A video passes when yt-dlp reports its licence as exactly
"Creative Commons Attribution license (reuse allowed)".

Good to know: the licence field is whatever the uploader set. A re-upload can carry a Creative
Commons flag that its uploader could not grant, and this script cannot tell. So check that a channel
is the original creator before trusting its videos.

Subcommands
  search    Creative-Commons-filtered YouTube search. Appends one row per result to a TSV
            (id, duration, channel, title). These rows are candidates; verify checks each one.
      python scripts/yt_cc_harvest.py search --query "pengajian bahasa jawa" \
          --out work/yt/pengajian.tsv
  channel   Write every video id of one channel to a text file, one id per line.
      python scripts/yt_cc_harvest.py channel --channel-id UC9lpTKwIHxURway1Zu0rHMA \
          --out work/yt/pojokpitu_ids.txt
  verify    Look up each id and append one JSON line per id to the evidence file: id, time of
            the check, licence, channel, channel id, duration and title, or the error text.
            Then write the approved ids.
      python scripts/yt_cc_harvest.py verify --ids work/yt/pojokpitu_ids.txt \
          --evidence work/yt/evidence.jsonl --out work/yt/approved_ids.txt
  download  For each id: a 16 kHz mono WAV, the video's info JSON and, unless --no-subs is given,
            Indonesian and Javanese subtitles, saved as <out-dir>/<channel id>/<video id>.<ext>.
      python scripts/yt_cc_harvest.py download --ids work/yt/approved_ids.txt \
          --out-dir work/yt/audio

Requires yt-dlp on PATH (pip install yt-dlp). The download step also needs ffmpeg, which yt-dlp
uses to write the WAV files.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import time
from pathlib import Path
from urllib.parse import quote

# The licence text yt-dlp reports for a CC-BY video. Only an exact match counts as approved.
CC_LICENSE = "Creative Commons Attribution license (reuse allowed)"

# URL parameter that restricts a YouTube search to Creative Commons results.
CC_SEARCH_FILTER = "&sp=EgIwAQ%3D%3D"

# What `verify` asks yt-dlp to print for one video: six tab-separated fields.
PRINT_FIELDS = ("%(id)s\t%(license)s\t%(channel)s\t%(channel_id)s\t"
                "%(duration)s\t%(title)s")


def run_ytdlp(args: list[str], timeout: int = 600) -> subprocess.CompletedProcess:
    """Run yt-dlp with `args` and return the finished process (stdout and stderr captured as text).

    A run that takes longer than `timeout` seconds raises subprocess.TimeoutExpired.
    """
    return subprocess.run(["yt-dlp", *args], capture_output=True, text=True,
                          timeout=timeout)


def read_ids(path: Path) -> list[str]:
    """Read video ids from a text file: the first field of every line.

    A plain list of ids works, and so does a TSV or a "|"-separated file with the id first, such as
    the output of `search`. Blank lines and lines starting with "#" are skipped.
    """
    ids = []
    for line in path.read_text().splitlines():
        token = line.strip().split("\t")[0].split("|")[0]
        if token and not token.startswith("#"):
            ids.append(token)
    return ids


def cmd_search(args) -> None:
    """`search`: run one Creative-Commons-filtered YouTube search and append the results to --out."""
    url = ("https://www.youtube.com/results?search_query="
           + quote(args.query) + CC_SEARCH_FILTER)

    # --flat-playlist lists the search results without extracting each video.
    proc = run_ytdlp(["--flat-playlist", "--print",
                      "%(id)s\t%(duration)s\t%(channel)s\t%(title)s", url])
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]

    # The file is opened in append mode, so repeated searches add to the same candidate list.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")

    # Report how much audio the results add up to. Rows without a numeric duration are left out
    # of the sum.
    total_s = sum(float(ln.split("\t")[1]) for ln in lines
                  if ln.split("\t")[1].replace(".", "", 1).isdigit())
    print(f"{args.query!r}: {len(lines)} CC-filtered results, "
          f"{total_s / 3600:.1f} h listed -> {args.out}")
    if proc.returncode != 0:
        print(f"(yt-dlp exited {proc.returncode}: {proc.stderr.strip()[:300]})")


def cmd_channel(args) -> None:
    """`channel`: list every video id on a channel's "videos" tab and write them to --out.

    One id per line. The file is rewritten on every run.
    """
    url = f"https://www.youtube.com/channel/{args.channel_id}/videos"
    proc = run_ytdlp(["--flat-playlist", "--print", "%(id)s", url],
                     timeout=1800)
    ids = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(ids) + "\n")
    print(f"{args.channel_id}: {len(ids)} videos -> {args.out}")


def cmd_verify(args) -> None:
    """`verify`: check the licence of each id, keep the evidence, and write the approved ids.

    The evidence file is append-only JSONL with one record per lookup. It also works as a cache:
    an id that already has a record is not looked up again, so an interrupted run can be restarted.
    """
    ids = read_ids(args.ids)

    # Collect the ids that already have an evidence record. Any record counts, including one that
    # holds an error.
    seen: set[str] = set()
    if args.evidence.exists():
        for line in args.evidence.read_text().splitlines():
            try:
                seen.add(json.loads(line)["id"])
            except (json.JSONDecodeError, KeyError):
                pass
    todo = [v for v in ids if v not in seen]
    print(f"{len(ids)} ids, {len(todo)} to verify ({len(seen)} cached)")

    # Look up the remaining ids one at a time. Each record is written and flushed straight away.
    args.evidence.parent.mkdir(parents=True, exist_ok=True)
    approved = errors = 0
    with open(args.evidence, "a", encoding="utf-8") as ev:
        for i, video_id in enumerate(todo, 1):
            # --skip-download: only the metadata fields are fetched, no media.
            proc = run_ytdlp(["--skip-download", "--print", PRINT_FIELDS,
                              f"https://www.youtube.com/watch?v={video_id}"],
                             timeout=120)
            record: dict = {"id": video_id,
                            "checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                        time.gmtime())}
            line = proc.stdout.strip()
            if proc.returncode == 0 and line:
                # Store the six fields that yt-dlp printed.
                parts = line.split("\t")
                keys = ["id", "license", "channel", "channel_id",
                        "duration", "title"]
                record.update(dict(zip(keys, parts)))
            else:
                # yt-dlp failed or printed nothing: keep the end of its error output instead.
                errors += 1
                record["error"] = proc.stderr.strip()[-300:]
            ev.write(json.dumps(record, ensure_ascii=False) + "\n")
            ev.flush()
            if record.get("license") == CC_LICENSE:
                approved += 1
            if i % 25 == 0:
                print(f"  ...{i}/{len(todo)} checked, {approved} CC so far")
            # Pause between lookups (--sleep seconds).
            time.sleep(args.sleep)

    # Build the approved list from the whole evidence file (earlier and new records), limited to
    # the ids requested in this run. The order follows the evidence file; each id is written once.
    cc_ids = []
    for line in args.evidence.read_text().splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("license") == CC_LICENSE and record["id"] in set(ids):
            cc_ids.append(record["id"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(dict.fromkeys(cc_ids)) + "\n")
    print(f"CC-verified: {len(set(cc_ids))}/{len(ids)} "
          f"({errors} errors) -> {args.out}; evidence in {args.evidence}")


def cmd_download(args) -> None:
    """`download`: fetch audio, metadata and (optionally) subtitles for every id in --ids.

    The list is downloaded as given. The licence check lives in `verify`, so pass its output here.
    The tier80c chain uses the audio only; scripts/segment_captions.py is the script that can
    read the subtitle files.
    """
    ids = read_ids(args.ids)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    failures = 0

    # Subtitles: uploaded and automatic captions in Indonesian (id) and Javanese (jv).
    sub_args = [] if args.no_subs else [
        "--write-subs", "--write-auto-subs", "--sub-langs", "id,jv"]

    for i, video_id in enumerate(ids, 1):
        # Take the best audio stream (m4a preferred) and convert it to 16 kHz mono WAV. The info
        # JSON is saved next to it. --no-overwrites leaves files that already exist untouched.
        proc = run_ytdlp([
            "-f", "ba[ext=m4a]/bestaudio", "-x", "--audio-format", "wav",
            "--postprocessor-args", "ffmpeg:-ac 1 -ar 16000",
            "--write-info-json", *sub_args, "--no-overwrites",
            "-o", str(args.out_dir / "%(channel_id)s/%(id)s.%(ext)s"),
            f"https://www.youtube.com/watch?v={video_id}",
        ], timeout=3600)
        if proc.returncode != 0:
            failures += 1
            print(f"  FAILED {video_id}: {proc.stderr.strip()[-200:]}")
        if i % 10 == 0:
            print(f"  ...{i}/{len(ids)} downloaded ({failures} failures)")

        # Pause between videos: --sleep seconds, or a random value in [sleep, 2 * sleep] with --jitter.
        delay = args.sleep
        if args.jitter:
            delay = random.uniform(args.sleep, 2 * args.sleep)
        time.sleep(delay)
    print(f"Done: {len(ids) - failures}/{len(ids)} downloaded to {args.out_dir}")


def main() -> None:
    """Parse the command line and run the chosen subcommand."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    # One sub-parser per subcommand. Each one stores its handler in `func`.
    p = sub.add_parser("search")
    p.add_argument("--query", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("channel")
    p.add_argument("--channel-id", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=cmd_channel)

    p = sub.add_parser("verify")
    p.add_argument("--ids", type=Path, required=True)
    p.add_argument("--evidence", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sleep", type=float, default=0.5)
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("download")
    p.add_argument("--ids", type=Path, required=True,
                   help="APPROVED ids only (from verify)")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--sleep", type=float, default=1.0)
    p.add_argument("--jitter", action="store_true",
                   help="Randomize each pause in [sleep, 2*sleep]")
    p.add_argument("--no-subs", action="store_true",
                   help="Skip subtitle downloads (their endpoint rate-limits "
                        "separately and a 429 fails the whole video)")
    p.set_defaults(func=cmd_download)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
