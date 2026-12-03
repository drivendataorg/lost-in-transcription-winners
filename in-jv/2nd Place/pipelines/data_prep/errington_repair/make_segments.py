#!/usr/bin/env python
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Write the list of audio segments for the recogniser to transcribe.

The recogniser is our fine-tuned Whisper-large-v3 model. decode.py runs it on a JSON list of segments, each
{"id", "rec", "start", "end"} with times in seconds. This script builds that list from one of two sources:

  --windows-dir DIR    the pause-based windows written by windows.py, for the first recogniser pass.
                       Ids are <rec>_wNNNN, where NNNN is the position of the window in its recording.
                       tiering.py forms the same ids to find a window again.
  --candidates FILE    the candidate clips written by make_clips.py (candidates.json), for the second pass.
                       Ids are taken over unchanged.

If both options are given, both sets go into the same list.

Reads:   DIR/rec*.windows.json and/or FILE.
Writes:  --out, the segments JSON.
Run:     python3 make_segments.py --windows-dir windows --out segments_p1.json
         python3 make_segments.py --candidates clips/candidates.json --out segments_p2.json
         run_alignment.sh calls it once after windows.py and once after make_clips.py.

Prints the number of segments and their total length in hours.
"""
import argparse, glob, json, os

ap = argparse.ArgumentParser()
ap.add_argument("--windows-dir")
ap.add_argument("--candidates")
ap.add_argument("--out", required=True)
a = ap.parse_args()

segs = []

# First pass: one segment per window, numbered in order within each recording.
if a.windows_dir:
    for p in sorted(glob.glob(os.path.join(a.windows_dir, "rec*.windows.json"))):
        W = json.load(open(p))
        for i, w in enumerate(W["windows"]):
            segs.append({"id": f"{W['rec']}_w{i:04d}", "rec": W["rec"], "start": w["start"], "end": w["end"]})

# Second pass: one segment per candidate clip, keeping only the four fields decode.py reads.
if a.candidates:
    for c in json.load(open(a.candidates)):
        segs.append({"id": c["id"], "rec": c["rec"], "start": c["start"], "end": c["end"]})

json.dump(segs, open(a.out, "w"))
print(f"segments: {len(segs)}, {sum(s['end']-s['start'] for s in segs)/3600:.2f} h")
