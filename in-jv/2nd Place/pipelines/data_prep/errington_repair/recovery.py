#!/usr/bin/env python
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Compare the repaired Errington tiers with the earlier Errington selections, by time overlap.

What it is for
    Before this repair pipeline, an earlier forced-alignment run over the same recordings had already
    produced clip selections. This script measures, in hours, how the new agreement tiers (GOLD, SILVER
    and the others assigned by tiering.py) and those earlier sets overlap: how much of each new tier lies
    inside each earlier set, and how much of each earlier set is covered by the new GOLD and SILVER rows.
    Only time intervals are compared; the texts play no part. It is a side report, not one of the stages
    in run_alignment.sh.

    The earlier sets, under the names used in the output
      old_all_true_clips      every clip marked exportable in the earlier run's clip table
      old_p99                 of those, the clips flagged p99 (p95 and p99 are that run's two score
                              thresholds, p99 being the stricter one)
      old_p95_only            the clips flagged p95 but not p99
      old_rejected_below_p95  the clips with neither flag
      old_errar_1604          the clips of the earlier 1,604-clip manifest
      old_213_higher_conf     the clips of the earlier 213-clip higher-confidence subset (if its file exists)

Reads
    --tiers     a row file of this pipeline, such as tiers.private.json from tiering.py; the rows are
                grouped by their `tier` field, which is the two-source tier
    --rec-ids   text file with one recording name per line in catalogue order; line 1 is rec01, line 2 is
                rec02, and so on, as everywhere in this pipeline
    --old-root  root of the working repository that holds the earlier selections; three tables are read
                from fixed relative paths inside it (see main)

Writes
    --out       one JSON file with the overlap figures in hours (also printed)

How it is run
    python recovery.py --tiers TIERS_JSON --rec-ids NAMES_TXT --old-root WORKING_REPO --out RESULT_JSON
"""
import argparse, collections, csv, json, os, re
import numpy as np

# Raise the csv module's field-size limit so that long TSV fields can be read.
csv.field_size_limit(10 ** 9)


def ivs_from_paths(paths, rec_idx):
    """Time intervals per recording, read off the clip file names.

    A name looks like <recording name>_<4 digits>_<start>-<end>.wav, with start and end as 8-digit
    millisecond values. `rec_idx` maps the recording name to its recNN id. Returns
    {recNN: [(start_s, end_s), ...]}; paths that do not fit the pattern are skipped.
    """
    out = collections.defaultdict(list)
    for p in paths:
        m = re.search(r"(JJE1-END\d\d-[AB])_(\d{4})_(\d{8})-(\d{8})\.wav$", p)
        if m:
            out[rec_idx[m.group(1)]].append((int(m.group(3)) / 1000, int(m.group(4)) / 1000))
    return out


def overlap(iv, ref):
    """Seconds of the interval `iv` that fall inside the `ref` intervals of the same recording.

    The pairwise overlaps are added up and the sum is capped at the length of `iv`.
    """
    s = 0.0
    for a, b in ref:
        s += max(0.0, min(iv[1], b) - max(iv[0], a))
    return min(s, iv[1] - iv[0])


def main():
    """Load the new tiers and the earlier sets as time intervals, then report their overlap both ways."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", required=True)
    ap.add_argument("--rec-ids", required=True)
    ap.add_argument("--old-root", required=True, help="repo root on MDC3")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    # Recording names in catalogue order -> rec01, rec02, ...
    ids = [l.strip() for l in open(a.rec_ids) if l.strip()]
    rec_idx = {n: f"rec{i + 1:02d}" for i, n in enumerate(ids)}

    # New side: the time intervals of the rows, by tier and recording.
    rows = json.load(open(a.tiers))["rows"]
    new = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        new[r["tier"]][r["rec"]].append((r["start"], r["end"]))

    # Old side, first table: the clip table of the earlier alignment (start and end in seconds). Only
    # clips marked exportable count. Each goes into one set according to its p99 / p95 flags, and
    # into the set of all clips.
    old = collections.defaultdict(lambda: collections.defaultdict(list))
    with open(os.path.join(a.old_root, "work/errington_align/clips_true.tsv")) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            rec = rec_idx[r["rec"]]
            iv = (float(r["a"]), float(r["b"]))
            if r["exportable"] != "1":
                continue
            key = "old_p99" if r["p99"] == "1" else (
                "old_p95_only" if r["p95"] == "1" else "old_rejected_below_p95")
            old[key][rec].append(iv)
            old["old_all_true_clips"][rec].append(iv)

    def clip_col(path):
        """The clip-path column of a TSV manifest ("clip", or "path" if there is no "clip") as a list."""
        with open(path, newline="", encoding="utf-8") as f:
            rd = csv.DictReader(f, delimiter="\t")
            col = next(c for c in ("clip", "path") if c in rd.fieldnames)
            return [row[col] for row in rd]

    # Old side, the two manifests: the earlier 1,604-clip manifest and, if the file is there, the 213-clip
    # higher-confidence subset. Only their clip-path column is used; the intervals come from the file names.
    old["old_errar_1604"] = ivs_from_paths(
        clip_col(os.path.join(a.old_root, "work/errington_arm/err_manifest.tsv")), rec_idx)
    hc = os.path.join(a.old_root, "work/review_20260921/errington/contrast_v1/higher_confidence.private.tsv")
    if os.path.exists(hc):
        old["old_213_higher_conf"] = ivs_from_paths(clip_col(hc), rec_idx)

    # Size of every earlier set, in hours and in clips.
    res = {
        "old_sets_hours": {
            k: round(sum(b - a_ for v in d.values() for a_, b in v) / 3600, 3) for k, d in old.items()
        },
        "old_sets_clips": {k: sum(len(v) for v in d.values()) for k, d in old.items()}
    }

    # New -> old: the hours of each new tier that lie inside each earlier set, and the hours that lie
    # outside every earlier clip that passed p95 (the p99 and p95-only sets together).
    cov = {}
    for t, d in new.items():
        tot = sum(b - a_ for v in d.values() for a_, b in v)
        row = {"hours": round(tot / 3600, 3)}
        for k, od in old.items():
            s = sum(overlap(iv, od.get(rec, [])) for rec, v in d.items() for iv in v)
            row["in_" + k] = round(s / 3600, 3)
        acc = sum(
            overlap(iv, od)
            for rec, v in d.items()
            for iv in v
            for od in [old["old_p99"].get(rec, []) + old["old_p95_only"].get(rec, [])])
        row["outside_old_p95_accepted"] = round((tot - acc) / 3600, 3)
        cov[t] = row
    res["new_tier_overlap_hours"] = cov

    # Old -> new: the hours and the share of each earlier set that the new GOLD and SILVER rows cover.
    keep = collections.defaultdict(list)
    for t in ("GOLD", "SILVER"):
        for rec, v in new.get(t, {}).items():
            keep[rec] += v
    ret = {}
    for k, od in old.items():
        tot = sum(b - a_ for v in od.values() for a_, b in v)
        s = sum(overlap(iv, keep.get(rec, [])) for rec, v in od.items() for iv in v)
        ret[k] = {
            "hours": round(tot / 3600, 3),
            "covered_by_new_gold_silver_hours": round(s / 3600, 3),
            "share": round(s / max(tot, 1e-9), 3)
        }
    res["old_set_retained_by_new_gold_silver"] = ret

    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
