#!/usr/bin/env python
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Export the final Errington tiers: cut the audio and write one manifest per tier.

What it is for
    The last step of the repair pipeline. It turns the row file of merge_tiers.py into audio clips and
    TSV manifests. GOLD, SILVER, MMS_ONLY and PSEUDO are the agreement tiers defined in tiering.py and
    merge_tiers.py. Two families of manifests are written:

      * the final tiers of merge_tiers.py, which add a third-party recogniser as a third source wherever
        its text covers a row;
      * the two-source tiers of tiering.py on their own (forced-alignment score and our own recogniser).

    The audio of a row is written once, and both families refer to the same files.

Reads
    --final      final_tiers.private.json from merge_tiers.py
    --audio-dir  the recordings as 16 kHz WAV files named <rec>.wav

Writes (under --root)
    audio/clips/<rec>/<id>.wav                  transcript clips
    audio/windows/<rec>/<id>.wav                pass-1 windows (the recogniser run on pause-bounded windows)
    manifests/errington_<tier>.tsv              final tiers: gold, silver, mms_only, pseudo
    manifests/two_source/errington2_<tier>.tsv  the same four tiers by the two-source rules
    SHA256SUMS                                  sha256 of every file under audio/ and manifests/

    Manifest columns: clip (absolute path), text, duration in seconds, group (the recording), tier,
    label_source, mms (the forced-alignment score), and three character error rates between the human
    transcript (h), our recogniser (r) and the third recogniser (g): cer_hr, cer_hg, cer_rg. The last
    column, third_src_covered, says whether the third recogniser's text covers the row. cer_hr is filled
    for transcript clips only; cer_hg, cer_rg and third_src_covered in the final family only.

How it is run
    python export_final.py --final FINAL_TIERS_JSON --audio-dir AUDIO_DIR --root EXPORT_DIR

Only aggregate figures are printed.
"""
import argparse, collections, csv, hashlib, json, os, sys
import soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import official_normalize

# The manifest columns, and the tiers that get a manifest.
COLS = [
    "clip", "text", "duration", "group", "tier", "label_source", "mms", "cer_hr", "cer_hg", "cer_rg",
    "third_src_covered"
]
EXPORT = ("GOLD", "SILVER", "MMS_ONLY", "PSEUDO")


def sha(p):
    """SHA-256 of the file `p`, read in 1 MiB blocks."""
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fmt(x):
    """A number with four decimals for a manifest cell; an empty cell for None."""
    return "" if x is None else f"{x:.4f}"


def main():
    """Cut the audio, write both manifest families and SHA256SUMS, then print the row and hour counts."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", required=True)
    ap.add_argument("--audio-dir", required=True)
    ap.add_argument("--root", required=True)
    a = ap.parse_args()
    rows = json.load(open(a.final))["rows"]

    # Cut the audio. Every row that is in an exported tier of either family gets one 16 kHz, 16-bit WAV.
    # Each recording is read once and kept in memory. `paths` keeps the absolute path and the exact
    # duration of every clip for the manifests.
    need = [r for r in rows if r["tier_final"] in EXPORT or r["tier"] in EXPORT]
    audio, paths = {}, {}
    for r in sorted(need, key=lambda r: (r["rec"], r["start"])):
        sub = "clips" if r["source"] == "transcript" else "windows"
        d = os.path.join(a.root, "audio", sub, r["rec"])
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, r["id"] + ".wav")
        if r["rec"] not in audio:
            x, sr = sf.read(os.path.join(a.audio_dir, r["rec"] + ".wav"), dtype="int16")
            assert sr == 16000
            audio[r["rec"]] = x
        s, e = int(round(r["start"] * 16000)), int(round(r["end"] * 16000))
        sf.write(p, audio[r["rec"]][s:e], 16000, subtype="PCM_16")
        paths[r["id"]] = (os.path.abspath(p), (e - s) / 16000)

    def label_source(r, final):
        """Where the text of row `r` comes from (the label_source column).

        Final family: the human transcript; our recogniser confirmed by the third source (SILVER rows
        that carry the recogniser's text); or our recogniser alone. Two-source family: the human
        transcript for transcript clips, the recogniser for windows.
        """
        if final:
            if r["label_src"] == "H":
                return "human_transcript"
            if r["source"] == "transcript" or r["tier_final"] == "SILVER":
                return "recogniser_third_src_consensus" if r["tier_final"] == "SILVER" else "recogniser"
            return "recogniser"
        return "human_transcript" if r["source"] == "transcript" else "recogniser"

    def text_of(r, final):
        """The manifest text of row `r` on one line (tabs and runs of whitespace become single spaces).

        In the final family a recogniser label first goes through the competition scorer's text
        normaliser, and a transcript label is taken as stored. The two-source family takes the row's
        stored label as it is.
        """
        if final:
            t = r["label_final"] if r["label_src"] == "H" else official_normalize(r["label_final"] or "")
        else:
            t = r["label"]
        return " ".join((t or "").replace("\t", " ").split())

    # Write the manifests: first the final family, then the two-source family, one file per tier.
    # `stats` and `secs` count the rows and the seconds of each manifest for the printed summary.
    stats = collections.Counter()
    secs = collections.Counter()
    os.makedirs(os.path.join(a.root, "manifests", "two_source"), exist_ok=True)
    for final in (True, False):
        for tier in EXPORT:
            key = "tier_final" if final else "tier"
            sel = sorted([r for r in rows if r[key] == tier], key=lambda r: (r["rec"], r["start"]))
            mp = os.path.join(
                a.root, "manifests", f"errington_{tier.lower()}.tsv"
            ) if final else os.path.join(
                a.root, "manifests", "two_source", f"errington2_{tier.lower()}.tsv"
            )
            with open(mp, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(
                    fh, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_NONE, escapechar="\\")
                w.writerow(COLS)
                for r in sel:
                    p, dur = paths[r["id"]]
                    # One cell per entry of COLS, in the same order.
                    w.writerow([
                        p,
                        text_of(r, final),
                        f"{dur:.3f}",
                        r["rec"],
                        tier,
                        label_source(r, final),
                        fmt(r.get("mms")),
                        fmt(r.get("cer")) if r["source"] == "transcript" else "",
                        fmt(r.get("cer_hg")) if final else "",
                        fmt(r.get("cer_rg")) if final else "",
                        int(bool(r.get("third_src_covered"))) if final else ""
                    ])
                    stats[("final" if final else "two_source", tier)] += 1
                    secs[("final" if final else "two_source", tier)] += dur

    # SHA256SUMS: one "<sha256>  <path relative to --root>" line for every file under audio/ and
    # manifests/, sorted by path.
    sums = []
    for dp, dn, fn in os.walk(os.path.join(a.root, "audio")):
        for f in sorted(fn):
            p = os.path.join(dp, f)
            sums.append((sha(p), os.path.relpath(p, a.root)))
    for dp, dn, fn in os.walk(os.path.join(a.root, "manifests")):
        for f in sorted(fn):
            p = os.path.join(dp, f)
            sums.append((sha(p), os.path.relpath(p, a.root)))
    with open(os.path.join(a.root, "SHA256SUMS"), "w") as fh:
        for h, p in sorted(sums, key=lambda x: x[1]):
            fh.write(f"{h}  {p}\n")

    # Summary: rows and hours per manifest, then the audio file count, audio bytes and checksum lines.
    tot = sum(
        os.path.getsize(os.path.join(dp, f))
        for dp, dn, fn in os.walk(os.path.join(a.root, "audio"))
        for f in fn)
    print(json.dumps(
        {f"{k[0]}/{k[1]}": {"rows": v, "hours": round(secs[k] / 3600, 3)} for k, v in sorted(stats.items())},
        indent=1))
    print("audio files", len(paths), "audio bytes", tot, "sha lines", len(sums))


if __name__ == "__main__":
    main()
