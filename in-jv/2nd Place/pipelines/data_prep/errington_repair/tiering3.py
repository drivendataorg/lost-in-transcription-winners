#!/usr/bin/env python
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Three-source view of the Errington tiers: a third recogniser joins as an extra agreement check.

What it is for
    tiering.py graded every row with two sources: the forced-alignment score and our own recogniser.
    This script adds a third one and applies the three-source rules to every row whose recording has
    third-source text.

    The sources of a row
      H  the human transcript that came with the recordings (transcript clips only)
      R  the output of our own recogniser: for transcript clips the hypothesis tiering.py stored
         (by default pass 2, the recogniser run on exactly that clip), for PSEUDO rows the text of the
         window (pass 1, the recogniser run on pause-bounded windows of the whole recording)
      G  the text of a third-party recogniser (`third_src` in the code). It is used only as an
         agreement check and never becomes a label.

    G comes as sentences with approximate, sentence-level time stamps. CER(x, G), the character error rate
    of x against G, is therefore "semi-global": x is compared with the best-matching stretch of the G
    sentences that overlap [start - 3 s, end + 3 s], and whatever G has before or after that stretch
    costs nothing.

    Rules (mms is a clip's forced-alignment score and MMS_BAR its bar, as in tiering.py)
      GOLD    there is a transcript, mms >= MMS_BAR, and CER(H,R) <= 0.15 or CER(H,G) <= 0.15 (label H)
      SILVER  not GOLD, and either the transcript agrees with a machine, CER(H,R) <= 0.30 or
              CER(H,G) <= 0.30 (label H), or the two machines agree with each other where the transcript
              is missing or disagrees, CER(R,G) <= 0.15 (label R)
      PSEUDO  every other row (label R)

    The outcome is stored per row as tier3 / label_src3; rows of a recording without any third-source
    text get tier3 = None. The final tiers are decided afterwards by merge_tiers.py, which takes its rows
    from this script's output file and applies the rules itself (it does not read tier3 or label_src3).

Reads
    --tiers          tiers.private.json from tiering.py
    --third-src-dir  directory with out/*.json, one file per chunk of a recording
                     (recording_index, and sentences with start_s / end_s / text)
    --work           the session directory (hyps_p1.jsonl is read from it)

Writes (into --out, which must already exist)
    tiers3.private.json      every input row, plus cer_hg, cer_rg, tier3 and label_src3
    tiering3_aggregate.json  agreement between the sources, tier transitions and totals (also printed)

How it is run
    python tiering3.py --tiers TIERS_JSON --third-src-dir THIRD_SRC_DIR --work WORK_DIR --out OUT_DIR
"""
import argparse, collections, glob, json, os, sys
import numba as nb
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import cer_form_folded, cer

# The alignment-score bar for GOLD, the same number as in tiering.py.
MMS_BAR = -1.793301500000001


@nb.njit(cache=True)
def _semiglobal(a, b):
    """Smallest edit distance between `a` and any contiguous stretch of `b` (both integer arrays).

    A standard edit-distance table with two changes: row 0 is all zeros, so the match may start anywhere
    in `b`, and the answer is the minimum of the last row, so it may end anywhere in `b`.
    """
    n, m = a.shape[0], b.shape[0]
    prev = np.zeros(m + 1, np.int64)            # free start in b
    cur = np.zeros(m + 1, np.int64)
    for i in range(1, n + 1):
        cur[0] = i
        for j in range(1, m + 1):
            c = prev[j - 1] + (0 if a[i - 1] == b[j - 1] else 1)
            d = prev[j] + 1
            e = cur[j - 1] + 1
            cur[j] = min(c, min(d, e))
        tmp = prev
        prev = cur
        cur = tmp
    best = prev[0]
    for j in range(1, m + 1):
        if prev[j] < best:
            best = prev[j]
    return best


def cer_semi(ref, g):
    """Semi-global CER: edit distance from `ref` to its best-matching stretch of `g`, over len(ref).

    Returns None for an empty `ref` and 1.0 when `g` is empty. Both strings are compared character by
    character (as arrays of code points).
    """
    if not ref:
        return None
    if not g:
        return 1.0
    a = np.frombuffer(ref.encode("utf-32-le"), dtype=np.uint32).astype(np.int64)
    b = np.frombuffer(g.encode("utf-32-le"), dtype=np.uint32).astype(np.int64)
    return _semiglobal(a, b) / len(ref)


def main():
    """Apply the three-source rules to every row, then write the row file and the aggregate report."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", required=True, help="tiers.private.json from tiering.py")
    ap.add_argument("--third-src-dir", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    T = json.load(open(a.tiers))
    rows = T["rows"]

    # Third-source sentences per recording as (start, end, text), sorted by start time.
    third = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(a.third_src_dir, "out", "*.json"))):
        d = json.load(open(f))
        rec = f"rec{int(d['recording_index']):02d}"
        for s in d.get("sentences", []):
            third[rec].append((float(s["start_s"]), float(s["end_s"]), s.get("text", "")))
    for rec in third:
        third[rec].sort()

    # First-to-last time span of the third-source sentences per recording (not used further below).
    covered = {rec: [(min(x[0] for x in v), max(x[1] for x in v))] for rec, v in third.items()}

    # All pass-1 decodes, keyed like PSEUDO rows (window id with "_w" turned into "_p"). Not used further
    # below: the loop takes R from the rows themselves.
    p1 = {}
    for l in open(os.path.join(a.work, "hyps_p1.jsonl")):
        h = json.loads(l)
        p1[h["id"].replace("_w", "_p")] = h

    # Go through the rows. `C` counts the tier transitions, `pair` collects the CERs of each source pair.
    out = []
    C = collections.Counter()
    pair = collections.defaultdict(list)
    for r in rows:
        rec, s, e = r["rec"], r["start"], r["end"]

        # No third-source text for this recording: pass the row on without a three-source tier.
        if rec not in third:
            out.append({**r, "tier3": None})
            C["no_third_src_for_recording"] += 1
            continue

        # The three texts in the folded comparison form of common.py (lower case, no diacritics or
        # punctuation, dh/th written as d/t). G is the text of the third-source sentences that overlap
        # the row's time span widened by 3 s on both sides.
        gtxt = " ".join(t for a_, b, t in third[rec] if b > s - 3 and a_ < e + 3)
        g = cer_form_folded(gtxt)
        R = cer_form_folded(r.get("hyp_text") if r["source"] == "transcript" else r["label"])
        H = cer_form_folded(r["label"]) if r["source"] == "transcript" else None

        # Pairwise CERs: H-R comes from tiering.py; H-G and R-G are semi-global against G.
        c_hr = r.get("cer") if H is not None else None
        c_hg = cer_semi(H, g) if H else None
        c_rg = cer_semi(R, g) if R else None
        for k, v in (("H-R", c_hr), ("H-G", c_hg), ("R-G", c_rg)):
            if v is not None:
                pair[k].append(v)

        # The rules from the header, strongest first. A row that meets none of them ends up as PSEUDO
        # with label source R, whatever its two-source tier was.
        tier = "PSEUDO"
        label_src = "R"
        if H is not None and r.get("mms", -99) >= MMS_BAR and (
                (c_hr is not None and c_hr <= .15) or (c_hg is not None and c_hg <= .15)):
            tier, label_src = "GOLD", "H"
        elif H is not None and ((c_hr is not None and c_hr <= .30) or (c_hg is not None and c_hg <= .30)):
            tier, label_src = "SILVER", "H"
        elif c_rg is not None and c_rg <= .15:
            tier, label_src = "SILVER", "R"
        elif r["tier"] == "PSEUDO":
            tier = "PSEUDO"
        else:
            tier = "PSEUDO" if r["source"] == "transcript" else "PSEUDO"
        out.append({**r, "cer_hg": c_hg, "cer_rg": c_rg, "tier3": tier, "label_src3": label_src})
        C[f"{r['tier']}->{tier}"] += 1

    # Row-level output.
    json.dump({"rows": out}, open(os.path.join(a.out, "tiers3.private.json"), "w"), ensure_ascii=False)

    def rate(v, t):
        """Share of the values in `v` that are at most `t` (None for an empty list)."""
        v = np.array(v)
        return round(float((v <= t).mean()), 3) if len(v) else None

    # Aggregate report: how often each pair of sources agrees (CER <= 0.15 and <= 0.30), the median CER
    # of each pair, the transitions from two-source to three-source tier, and clips and hours per tier.
    agg = {
        "pairwise_agreement_share_cer_le_0.15": {k: rate(v, .15) for k, v in pair.items()},
        "pairwise_agreement_share_cer_le_0.30": {k: rate(v, .30) for k, v in pair.items()},
        "pairwise_cer_median": {k: round(float(np.median(v)), 3) for k, v in pair.items() if v},
        "transitions": dict(C)
    }
    tot = collections.defaultdict(lambda: [0, 0.0])
    for r in out:
        if r.get("tier3"):
            tot[r["tier3"]][0] += 1
            tot[r["tier3"]][1] += r["dur"]
    agg["totals3"] = {k: {"clips": v[0], "hours": round(v[1] / 3600, 3)} for k, v in tot.items()}
    json.dump(agg, open(os.path.join(a.out, "tiering3_aggregate.json"), "w"), indent=1)
    print(json.dumps(agg, indent=1))


if __name__ == "__main__":
    main()
