# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Cut caption-bearing audio into training segments by caption timing.

An alternative to segment_long_audio.py: instead of cutting at pauses, this script follows the
timing of a video's WebVTT captions and takes the caption text as the transcript. The tier80c chain
(scripts/build_injv_tier.sh, which builds the CC-BY YouTube training tier) does not call it.

For each video id with a caption file <id>*.vtt and a matching <id>.wav (16 kHz mono, as written by
yt_cc_harvest.py download), it
  1. reads the caption cues and tidies them: markup and bracketed stage directions are removed, and
     repeated rolling captions are merged;
  2. joins consecutive cues into segments of at most --max-seconds, never splitting a cue;
  3. pads each segment by 0.15 s on each side and cuts the audio;
  4. normalises the text with the track's normaliser.

Reads   --subs DIR with the .vtt files, --audio DIR with the .wav files and, optionally, --ids FILE
        with one video id per line (default: every caption file in --subs).
Writes  <out>/clips/<id>_<start in ms>.wav and <out>/manifest.tsv with the columns clip, text,
        speaker, session. Speaker and session are both the video id.
Prints  aggregates only: counts, hours, and duration / words-per-second summaries.

Usage:
  python scripts/segment_captions.py --subs <subs dir> --audio <audio dir> --out <out dir> \
      [--max-seconds 20] [--norm injv] [--ids ids.txt]

--norm injv (the default) uses training/text_norm.py, the normaliser of the Indonesian-Javanese
track, and is the choice for this track. --norm nahuatl imports text_norm_nahuatl, the normaliser
of the competition's Nahuatl track; that module belongs to the Nahuatl track's code.
"""
from __future__ import annotations
import argparse, csv, re, statistics, sys
from collections import Counter
from pathlib import Path
import soundfile as sf

# Make training/text_norm.py importable. The normaliser itself is imported in main().
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "training"))

# One WebVTT cue: "HH:MM:SS.mmm --> HH:MM:SS.mmm", optional settings on the same line, then the cue
# text up to the next blank line or the end of the file.
CUE = re.compile(
    r"(\d\d):(\d\d):(\d\d)\.(\d{3}) --> (\d\d):(\d\d):(\d\d)\.(\d{3})[^\n]*\n(.*?)(?=\n\n|\Z)", re.S
)


def parse_vtt(path: Path):
    """Read a WebVTT file and return its cues as (start, end, text) tuples, times in seconds.

    Markup tags and [bracketed] or (parenthesised) stage directions are removed. Cues that end up
    empty, or that do not end after they start, are skipped. Rolling captions, where the same text
    is repeated in back-to-back cues, are merged into one cue.
    """
    txt = path.read_text(encoding="utf-8", errors="replace")
    cues = []
    for m in CUE.finditer(txt):
        a = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]) + int(m[4]) / 1000
        b = int(m[5]) * 3600 + int(m[6]) * 60 + int(m[7]) + int(m[8]) / 1000
        body = re.sub(r"<[^>]+>", " ", m[9])
        body = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", body)   # stage directions
        body = " ".join(body.split())
        if b > a and body:
            cues.append((a, b, body))

    # De-duplicate rolling captions: a cue with the same text as the previous one that starts no
    # later than 0.05 s after it ends only extends the previous cue.
    out = []
    for a, b, t in cues:
        if out and out[-1][2] == t and a <= out[-1][1] + 0.05:
            out[-1] = (out[-1][0], b, t)
        else:
            out.append((a, b, t))
    return out


def main():
    """Segment every listed video and write the manifest. The module header lists the steps."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--subs", type=Path, required=True)
    ap.add_argument("--audio", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-seconds", type=float, default=20.0)
    ap.add_argument("--norm", choices=["nahuatl", "injv"], default="injv")
    ap.add_argument("--ids", type=Path)
    a = ap.parse_args()

    # Pick the track's text normaliser. N(text) returns a transcript in the form the scorer compares.
    if a.norm == "nahuatl":
        from text_norm_nahuatl import normalize_text as N
    else:
        from text_norm import normalize_text as N

    (a.out / "clips").mkdir(parents=True, exist_ok=True)

    # Video ids to process: the lines of --ids, or else one entry per caption file in --subs (the
    # file name up to its first dot, so a video with several caption files appears once per file
    # and its segments are then written to the manifest once per entry).
    ids = (
        [l.strip() for l in open(a.ids)]
        if a.ids
        else [p.stem.split(".")[0] for p in a.subs.glob("*.vtt")]
    )

    rows = []
    stats = Counter()
    durs = []
    wps = []
    for vid in ids:
        # Take the first caption file whose name starts with this id (in name order) and the
        # matching audio file. Skip the video if either is missing or the captions hold no cues.
        vtts = sorted(a.subs.glob(f"{vid}*.vtt"))
        wav = a.audio / f"{vid}.wav"
        if not vtts or not wav.exists():
            stats["missing_vtt_or_wav"] += 1
            continue
        cues = parse_vtt(vtts[0])
        if not cues:
            stats["no_cues"] += 1
            continue
        info = sf.info(str(wav))
        sr = info.samplerate
        total = info.duration

        # Join consecutive cues into segments. A cue joins the current segment while the segment
        # stays within --max-seconds and the gap to the previous cue is under 1.5 s. Otherwise it
        # starts a new segment. Cues are never split, so one long cue is a segment of its own.
        segs = []
        cur = None
        for s, e, t in cues:
            if cur and (e - cur[0]) <= a.max_seconds and (s - cur[1]) < 1.5:
                cur = (cur[0], e, cur[2] + " " + t)
            else:
                if cur:
                    segs.append(cur)
                cur = (s, e, t)
        if cur:
            segs.append(cur)

        for k, (s, e, t) in enumerate(segs):
            # Pad 0.15 s on each side, staying inside the file. Keep segments of 0.5 to 30 s.
            s0 = max(0.0, s - 0.15)
            e0 = min(total, e + 0.15)
            if e0 - s0 < 0.5 or e0 - s0 > 30:
                stats["dropped_len"] += 1
                continue

            # Caption-orthography fold, applied before the track normaliser whichever --norm is
            # chosen. It follows the Huasteca caption orthography of the Nahuatl track, whose
            # development set writes the saltillo as j.
            t2 = (
                t.replace("\uA78C", "j")    # ꞌ saltillo letter -> j
                .replace("\u02BC", "j")     # ʼ modifier apostrophe -> j
                .replace("\u0289", "u")     # ʉ barred u -> u
                .replace("\u0331", "")      # combining macron below: dropped
                .replace("\u2015", " ")     # horizontal bar -> space
                .replace("\u2011", " ")     # non-breaking hyphen -> space
                .replace("\u201C", " ")     # curly double quotes -> space
                .replace("\u201D", " ")
                .replace("\u2018", " ")     # curly single quotes -> space
                .replace("\u2019", " ")
            )
            text = N(t2).strip()
            if not re.search(r"\w", text):
                stats["empty_after_norm"] += 1
                continue

            # Cut the audio unless the clip already exists. The clip name carries the padded start
            # time in milliseconds. The samples are copied at the source's sample rate.
            clip = a.out / "clips" / f"{vid}_{int(s0*1000):08d}.wav"
            if not clip.exists():
                x, _ = sf.read(str(wav), start=int(s0 * sr), stop=int(e0 * sr), dtype="int16")
                sf.write(str(clip), x, sr)
            rows.append((str(clip.resolve()), text, vid, vid))
            durs.append(e0 - s0)
            wps.append(len(text.split()) / (e0 - s0))
            stats["kept"] += 1

    # Write the manifest. Speaker and session are both the video id.
    with open(a.out / "manifest.tsv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["clip", "text", "speaker", "session"])
        w.writerows(rows)

    # Aggregates only: totals, the median clip length, and the median and 90th-percentile words
    # per second, followed by the per-reason counters.
    if durs:
        print(f"segments kept={len(rows)} hours={sum(durs)/3600:.2f} videos={len({r[2] for r in rows})} median_dur={statistics.median(durs):.1f}s words/s median={statistics.median(wps):.2f} p90={sorted(wps)[int(0.9*len(wps))]:.2f}")
    print("stats:", dict(stats), "->", a.out / "manifest.tsv")


if __name__ == "__main__":
    main()
