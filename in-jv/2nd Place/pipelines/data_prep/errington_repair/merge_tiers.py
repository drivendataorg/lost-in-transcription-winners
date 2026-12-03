#!/usr/bin/env python
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Final Errington tiers: three sources where the third recogniser covers a row, two sources elsewhere.

What it is for
    This step decides the final tier and the label of every row. It applies the tier rules to the rows
    of tiering.py (handed on by tiering3.py) and uses the third recogniser only where its text is usable:
    chunks that its quality check flags as truncated or empty (or, if the summary has no per-chunk
    metrics, every chunk it lists as failing) are ignored, and a row counts as covered only if at least
    90 % of its duration lies inside the remaining chunks. For a row that is not covered, the rules
    reduce to the two-source rules of tiering.py.

    Sources: H = the human transcript that came with the recordings, R = our own recogniser, G = the
    third-party recogniser (an agreement check only; its text never becomes a label). CER is the character
    error rate. CER(x, G) is semi-global as in tiering3.py: x against the best-matching stretch of the G
    sentences that overlap [start - 3 s, end + 3 s].

    Rules, strongest first. mms is a clip's forced-alignment score; its bar MMS_BAR stays a condition
    for GOLD.
      transcript clips
        GOLD       label H   mms >= MMS_BAR and (CER(H,R) <= 0.15 or CER(H,G) <= 0.15)
        SILVER(H)  label H   CER(H,R) <= 0.30 or CER(H,G) <= 0.30
        SILVER(R)  label R   CER(R,G) <= 0.15: the two machines agree where the transcript does not
        MMS_ONLY   label H   none of the above, but mms >= MMS_BAR (kept apart as a tier of its own)
        REJECT     no label  everything else (not exported)
      pass-1 windows (the recogniser run on pause-bounded windows; these are the PSEUDO rows of
      tiering.py: no transcript, or the transcript disagreed)
        SILVER(R)  label R   CER(R,G) <= 0.15
        PSEUDO     label R   otherwise

    Last, a window that shares more than 0.5 s with exported transcript clips (GOLD, SILVER, MMS_ONLY)
    is marked DROPPED_OVERLAP, so that the manifests stay time-disjoint.

Reads
    --tiers          the row file; run_alignment.sh passes tiers3.private.json from tiering3.py
    --third-src-dir  directory with out/*.json, one file per chunk of a recording (recording_index,
                     chunk_start_s, chunk_end_s, and sentences with start_s / end_s / text)
    --qc             the third source's quality-check summary (JSON): per-chunk metrics with the list of
                     failed checks, or else a plain list of failing chunks

Writes (into --out, which must already exist)
    final_tiers.private.json  every row, plus third_src_covered, cer_hg, cer_rg, tier_final, label_src
                              and label_final
    final_aggregate.json      clips and hours per final tier, agreement between the sources, transitions

How it is run
    python merge_tiers.py --tiers TIERS3_JSON --third-src-dir THIRD_SRC_DIR --qc QC_JSON --out OUT_DIR

Only aggregate figures are printed.
"""
import argparse, collections, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import cer_form_folded
from tiering3 import cer_semi

# The alignment-score bar for GOLD, the same number as in tiering.py.
MMS_BAR = -1.793301500000001


def main():
    """Decide the final tier and label of every row, then write the row file and the aggregate report."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", required=True)
    ap.add_argument("--third-src-dir", required=True)
    ap.add_argument(
        "--qc", required=True,
        help="third_src_qc.aggregate.json with per_chunk_metrics or failing_chunks")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = json.load(open(a.tiers))["rows"]

    # Third-source chunks to ignore: those whose quality check reports a truncated or an empty / very
    # short output. If the summary has no per-chunk metrics, its list of failing chunks is used instead.
    qc = json.load(open(a.qc))
    per = qc.get("per_chunk_metrics") or []
    bad = {
        r["chunk"] for r in per
        if set(r.get("fails", [])) & {"truncated_output_span_lt_0.5", "empty_or_very_short"}
    }
    if not per:
        bad = set(qc.get("failing_chunks", []))

    # Load the remaining chunks. Per recording: the time span of each chunk, and its sentences as
    # (start, end, text).
    third = collections.defaultdict(list)
    span = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(a.third_src_dir, "out", "*.json"))):
        name = os.path.basename(f)[:-5]
        if name in bad:
            continue
        d = json.load(open(f))
        rec = f"rec{int(d['recording_index']):02d}"
        span[rec].append((float(d["chunk_start_s"]), float(d["chunk_end_s"])))
        for s in d.get("sentences", []):
            third[rec].append((float(s["start_s"]), float(s["end_s"]), s.get("text", "")))

    def covered(rec, s, e):
        """True if at least 90 % of [s, e] lies inside the usable third-source chunks of `rec`."""
        c = sum(max(0.0, min(e, b) - max(s, a_)) for a_, b in span.get(rec, []))
        return c >= 0.9 * (e - s)

    def gtext(rec, s, e):
        """Third-source text around [s, e]: the sentences overlapping [s - 3, e + 3], in folded form."""
        return cer_form_folded(" ".join(t for a_, b, t in third.get(rec, []) if b > s - 3 and a_ < e + 3))

    # Decide every row. `pair` collects the CERs of each source pair, `trans` counts the transitions
    # from the two-source tier to the final one.
    out, pair, trans = [], collections.defaultdict(list), collections.Counter()
    for r in rows:
        rec, s, e = r["rec"], r["start"], r["end"]
        cov = covered(rec, s, e)
        g = gtext(rec, s, e) if cov else None

        if r["source"] == "transcript":
            # Transcript clip. H-R comes from tiering.py; H-G and R-G exist only where G covers the clip.
            H, R = cer_form_folded(r["label"]), cer_form_folded(r["hyp_text"])
            c_hr = r["cer"]
            c_hg = cer_semi(H, g) if cov else None
            c_rg = cer_semi(R, g) if (cov and R) else None

            # The rules from the header, strongest first.
            if r["mms"] >= MMS_BAR and (
                    (c_hr is not None and c_hr <= .15) or (c_hg is not None and c_hg <= .15)):
                t, src = "GOLD", "H"
            elif (c_hr is not None and c_hr <= .30) or (c_hg is not None and c_hg <= .30):
                t, src = "SILVER", "H"
            elif c_rg is not None and c_rg <= .15:
                t, src = "SILVER", "R"
            elif r["mms"] >= MMS_BAR:
                t, src = "MMS_ONLY", "H"
            else:
                t, src = "REJECT", None
            for k, v in (("H-R", c_hr), ("H-G", c_hg), ("R-G", c_rg)):
                if v is not None:
                    pair[k].append(v)

            # The label follows the source: the transcript text, our recogniser's text, or none.
            label = r["label"] if src == "H" else (r["hyp_text"] if src == "R" else None)
        else:
            # Pass-1 window. There is no transcript side, so only R-G can lift it from PSEUDO to SILVER.
            R = cer_form_folded(r["label"])
            c_rg = cer_semi(R, g) if (cov and R) else None
            c_hr = c_hg = None
            if c_rg is not None:
                pair["R-G (windows)"].append(c_rg)
            t, src = ("SILVER", "R") if (c_rg is not None and c_rg <= .15) else ("PSEUDO", "R")
            label = r["label"]

        trans[f"{r['tier']}->{t}{'(' + src + ')' if src else ''}{'' if cov else ' [no third source]'}"] += 1
        out.append({
            **r,
            "third_src_covered": cov,
            "cer_hg": c_hg,
            "cer_rg": c_rg,
            "tier_final": t,
            "label_src": src,
            "label_final": label
        })

    # Keep the manifests time-disjoint: a window that shares more than 0.5 s with exported transcript
    # clips is dropped. This can happen now because the third source can promote a transcript clip that
    # the two-source rules had rejected.
    keep = collections.defaultdict(list)
    for r in out:
        if r["source"] == "transcript" and r["tier_final"] in ("GOLD", "SILVER", "MMS_ONLY"):
            keep[r["rec"]].append((r["start"], r["end"]))
    dropped = 0
    for r in out:
        if r["source"] != "transcript" and r["tier_final"] in ("SILVER", "PSEUDO"):
            ov = sum(max(0.0, min(r["end"], b) - max(r["start"], a_)) for a_, b in keep.get(r["rec"], []))
            if ov > 0.5:
                r["tier_final"] = "DROPPED_OVERLAP"
                dropped += 1

    # Row-level output.
    json.dump({"rows": out}, open(os.path.join(a.out, "final_tiers.private.json"), "w"), ensure_ascii=False)

    # Clips and hours per final tier, overall and per recording. SILVER rows labelled by the recogniser
    # are counted apart as "SILVER(R)".
    tot = collections.defaultdict(lambda: [0, 0.0])
    per_rec = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0.0]))
    for r in out:
        k = r["tier_final"] + ("(R)" if r.get("label_src") == "R" and r["tier_final"] == "SILVER" else "")
        tot[k][0] += 1
        tot[k][1] += r["dur"]
        per_rec[r["rec"]][k][0] += 1
        per_rec[r["rec"]][k][1] += r["dur"]

    # Share of the values in `v` that are at most `t`.
    rate = lambda v, t: round(float((np.array(v) <= t).mean()), 3) if v else None

    # Aggregate report: how much of the material the third source covers, how often each pair of sources
    # agrees, the totals above, and the tier transitions.
    agg = {
        "third_src_chunks_used": sum(len(v) for v in span.values()),
        "third_src_chunks_ignored_failed_qc": sorted(bad),
        "third_src_covered_rows": sum(1 for r in out if r["third_src_covered"]),
        "rows": len(out),
        "third_src_covered_hours_of_rows": round(
            sum(r["dur"] for r in out if r["third_src_covered"]) / 3600, 3),
        "pairwise_n": {k: len(v) for k, v in pair.items()},
        "pairwise_agreement_share_cer_le_0.15": {k: rate(v, .15) for k, v in pair.items()},
        "pairwise_agreement_share_cer_le_0.30": {k: rate(v, .30) for k, v in pair.items()},
        "pairwise_cer_median": {k: round(float(np.median(v)), 3) for k, v in pair.items() if v},
        "totals_final": {k: {"clips": v[0], "hours": round(v[1] / 3600, 3)} for k, v in sorted(tot.items())},
        "per_recording_final": {
            rec: {k: {"clips": v[0], "hours": round(v[1] / 3600, 3)} for k, v in d.items()}
            for rec, d in sorted(per_rec.items())
        },
        "transitions_from_two_source": dict(sorted(trans.items())),
        "windows_dropped_for_overlap": dropped
    }

    # Save the full report and print its main parts.
    json.dump(agg, open(os.path.join(a.out, "final_aggregate.json"), "w"), indent=1)
    print(json.dumps(
        {
            k: agg[k]
            for k in (
                "third_src_chunks_used", "third_src_covered_rows", "rows", "pairwise_n",
                "pairwise_agreement_share_cer_le_0.15", "pairwise_agreement_share_cer_le_0.30",
                "pairwise_cer_median", "totals_final", "windows_dropped_for_overlap")
        },
        indent=1))


if __name__ == "__main__":
    main()
