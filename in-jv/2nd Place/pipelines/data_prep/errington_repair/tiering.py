#!/usr/bin/env python
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Two-source tiering of the Errington clips: how far can each clip's text be trusted?

What it is for
    The Errington field recordings come with typed transcripts that have no time stamps. Earlier stages of
    this pipeline placed the transcript in time and cut candidate clips (make_clips.py). This script grades
    every candidate with two independent checks and files it under a tier:

      * the forced-alignment score of the clip ("mms"), from the MMS_FA alignment in ctc_align.py (MMS_FA
        is torchaudio's multilingual forced aligner). It is the mean of the clip's per-word
        log-probability scores, closer to zero is better, and says how well the audio fits the words
        where they were placed;
      * the character error rate (CER) between the transcript text and what our own recogniser hears in
        exactly that clip. The recogniser is "C2s2": the three-seed weight average of the two-stage
        curriculum behind our earlier submission 3006.

    Tiers of transcript clips
      GOLD      mms >= MMS_BAR and CER <= 0.15
      SILVER    not GOLD, CER <= 0.30
      MMS_ONLY  mms >= MMS_BAR but CER > 0.30 (kept apart as a tier of its own)
      REJECT    everything else

    PSEUDO rows cover stretches that have no accepted transcript clip. They come from "pass 1", the
    recogniser run over pause-bounded windows of each whole recording ("pass 2" is the recogniser run on
    the exact candidate clips). A window becomes a PSEUDO row if it is at least 5 s long, shares at most
    0.5 s with GOLD, SILVER and MMS_ONLY clips, and its text passes a few sanity filters. Its label is the
    recogniser's own output, so it is a weak label.

    tiering3.py and merge_tiers.py later add a third source to these two.

Reads (all inside --work)
    clips/candidates.json        candidate clips with transcript text and mms score (make_clips.py)
    clips/null_scores.json       score percentiles of this run's rotation null, i.e. of recordings aligned
                                 against a transcript that is not their own (reported, not applied)
    hypwords/rec*.hypwords.json  pass-1 recogniser words with their times (ctc_align.py hyps)
    hyps_p1.jsonl                pass-1 decodes, one per window (decode.py)
    hyps_p2.jsonl                pass-2 decodes, one per candidate clip (decode.py); the default hypotheses
    windows/rec*.windows.json    the windows and their speech fraction (windows.py)

Writes (into --out)
    tiers.private.json      the thresholds, then one row per transcript clip and PSEUDO window (with texts)
    tiering_aggregate.json  counts, hours and histograms only

How it is run
    python tiering.py --work WORK_DIR --out OUT_DIR [--untranscribed rec08,rec24,rec27]
                      [--hyp-source p2|p1slice]

    --untranscribed lists the recordings that have no transcript; it only sets the `reason` field of
    PSEUDO rows. Only aggregate figures are printed.
"""
import argparse, collections, glob, json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import cer_form, cer_form_folded, cer, official_normalize

# The alignment-score bar for GOLD. It is a fixed number taken over from our earlier alignment of these
# recordings: the 99th percentile of that run's rotation null, i.e. of the scores reached when a recording
# is aligned against a transcript that is not its own. The team's earlier higher-confidence subset of
# these clips was drawn from the clips above this same bar.
MMS_BAR = -1.793301500000001

# CER limits for GOLD and SILVER.
CER_GOLD, CER_SILVER = 0.15, 0.30


def loop_sig(words, n=3, rep=4):
    """True if some run of `n` consecutive words occurs at least `rep` times: a decoder stuck in a loop."""
    c = collections.Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
    return bool(c) and max(c.values()) >= rep


def hist(v, edges):
    """Histogram of `v` over the bin `edges`, as a {"[lo,hi)": count} dict for the JSON report."""
    h, _ = np.histogram(np.asarray(v, float), bins=edges)
    return {f"[{edges[i]:.2f},{edges[i+1]:.2f})": int(h[i]) for i in range(len(h))}


def main():
    """Tier the transcript clips, pick the PSEUDO windows, then write the row file and the report."""
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--work", required=True,
        help="session dir with clips/, hyps_p1.jsonl, hyps_p2.jsonl, windows/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--untranscribed", default="rec08,rec24,rec27")
    ap.add_argument(
        "--hyp-source", default="p2", choices=["p2", "p1slice"],
        help="p2: exact-clip recogniser decode; p1slice: pass-1 window words (timed inside their windows) sliced to the clip")
    a = ap.parse_args()
    W = a.work
    os.makedirs(a.out, exist_ok=True)

    # Candidate clips from make_clips.py, and this run's rotation-null percentiles (reported only).
    cands = json.load(open(os.path.join(W, "clips/candidates.json")))
    nullS = json.load(open(os.path.join(W, "clips/null_scores.json")))
    h2 = {}

    # Pass-1 recogniser words with their times, per recording. Each entry is
    # (centre time, window id, word index inside the window, subword); the list is sorted by time.
    hw = {}
    for p in glob.glob(os.path.join(W, "hypwords", "rec*.hypwords.json")):
        d = json.load(open(p))
        ws = []
        for win in d["windows"]:
            last = None
            for wi, sw, s0, e0, sc in win["words"]:
                ws.append((0.5 * (s0 + e0), win["id"], wi, sw))
        hw[d["rec"]] = sorted(ws)

    # The pass-1 text of every window as a word list, normalised the way the competition scorer does it.
    p1text = {}
    for l in open(os.path.join(W, "hyps_p1.jsonl")):
        r = json.loads(l)
        p1text[r["id"]] = official_normalize(r["text"] or "").split()

    def sliced(rec, s0, e0):
        """The pass-1 words of recording `rec` whose centre time lies in [s0, e0), as one string."""
        out, seen = [], set()
        for c, wid, wi, sw in hw.get(rec, []):
            if s0 <= c < e0 and (wid, wi) not in seen:
                seen.add((wid, wi))
                toks = p1text.get(wid, [])
                if wi < len(toks):
                    out.append(toks[wi])
        return " ".join(out)

    # One recogniser hypothesis per candidate clip: the pass-2 decode of exactly that clip (default), or
    # the pass-1 words that fall inside the clip (--hyp-source p1slice; no score or compression ratio then).
    if a.hyp_source == "p2":
        for l in open(os.path.join(W, "hyps_p2.jsonl")):
            r = json.loads(l)
            h2[r["id"]] = r
    else:
        for c in cands:
            h2[c["id"]] = {"text": sliced(c["rec"], c["start"], c["end"]), "score": None, "cr": None}

    # Grade every transcript clip that has a hypothesis.
    rows = []
    for c in cands:
        h = h2.get(c["id"])
        if h is None:
            continue

        # CER of the recogniser output against the transcript text. Both sides go through the scorer's
        # normaliser and are lower-cased, with diacritics and punctuation stripped (apostrophes stay).
        # The "folded" form, which the tiers use, also writes dh/th as d/t and drops the apostrophes, so
        # that spelling conventions do not count as errors. The CER without that folding is kept as cer_raw.
        ref_f, hyp_f = cer_form_folded(c["label"]), cer_form_folded(h["text"])
        ref_r, hyp_r = cer_form(c["label"]), cer_form(h["text"])
        cf = cer(ref_f, hyp_f)
        cr_ = cer(ref_r, hyp_r)

        # The same check against the pass-1 words sliced to the clip (reported only).
        c_slice = cer(ref_f, cer_form_folded(sliced(c["rec"], c["start"], c["end"])))

        # A word-level view from the longest common subsequence of words: the share of recogniser words
        # found in the transcript (precision) and the share of transcript words the recogniser found (recall).
        from rapidfuzz.distance import LCSseq
        rw, hw_ = ref_f.split(), hyp_f.split()
        lcs = LCSseq.similarity(rw, hw_) if rw and hw_ else 0
        hyp_prec = lcs / len(hw_) if hw_ else None
        lab_rec = lcs / len(rw) if rw else None
        dur = c["end"] - c["start"]

        # The tier rules from the header.
        tier = "GOLD" if (c["mms"] >= MMS_BAR and cf is not None and cf <= CER_GOLD) else (
            "SILVER" if (cf is not None and cf <= CER_SILVER) else (
                "MMS_ONLY" if c["mms"] >= MMS_BAR else "REJECT"))
        rows.append({
            **c,
            "dur": round(dur, 3),
            "cer": None if cf is None else round(cf, 4),
            "cer_raw": None if cr_ is None else round(cr_, 4),
            "hyp_score": h.get("score"),
            "hyp_cr": h.get("cr"),
            "hyp_chars": len(hyp_f.replace(" ", "")),
            "cer_p1slice": None if c_slice is None else round(c_slice, 4),
            "hyp_word_precision": None if hyp_prec is None else round(hyp_prec, 3),
            "label_word_recall": None if lab_rec is None else round(lab_rec, 3),
            "hyp_text": h["text"],
            "tier": tier,
            "source": "transcript"
        })

    # The GOLD rows on their own (not used further below).
    gold = [r for r in rows if r["tier"] == "GOLD"]

    # Calibrate the PSEUDO filters where the recogniser is already confirmed: on pass-1 windows that are
    # covered to at least 80 % by GOLD or SILVER clips. From those windows we take the 5th percentile of
    # the decode score as the confidence floor, and the 1st to 99th percentile of characters per second
    # as the plausible speaking-rate band. Without any such window the fallbacks are -10.0 and 3 to 20.
    gold_iv = collections.defaultdict(list)
    for r in rows:
        if r["tier"] in ("GOLD", "SILVER"):
            gold_iv[r["rec"]].append((r["start"], r["end"]))
    cal_s, cal_r = [], []
    for l in open(os.path.join(W, "hyps_p1.jsonl")):
        h = json.loads(l)
        d_ = h["end"] - h["start"]
        cov = sum(max(0.0, min(h["end"], b) - max(h["start"], a_)) for a_, b in gold_iv.get(h["rec"], []))
        if d_ > 0 and cov / d_ >= 0.8:
            if h.get("score") is not None:
                cal_s.append(h["score"])
            cal_r.append(len(cer_form(official_normalize(h["text"] or "")).replace(" ", "")) / d_)
    score_min = float(np.percentile(cal_s, 5)) if cal_s else -10.0
    rate_lo, rate_hi = (
        float(np.percentile(cal_r, 1)), float(np.percentile(cal_r, 99))
    ) if cal_r else (3.0, 20.0)
    n_cal = len(cal_r)

    # Time spans that PSEUDO windows must stay clear of, so that the manifests stay time-disjoint.
    kept_iv = collections.defaultdict(list)
    for r in rows:
        if r["tier"] in ("GOLD", "SILVER", "MMS_ONLY"):
            kept_iv[r["rec"]].append((r["start"], r["end"]))

    # Every transcript clip with its tier; used below to say why a window has no accepted transcript.
    cand_iv = collections.defaultdict(list)
    for r in rows:
        cand_iv[r["rec"]].append((r["start"], r["end"], r["tier"]))

    # Speech fraction of each window, under the window id that make_segments.py also gave the decodes.
    speech = {}
    for p in glob.glob(os.path.join(W, "windows", "rec*.windows.json")):
        Wj = json.load(open(p))
        for i, w in enumerate(Wj["windows"]):
            speech[f"{Wj['rec']}_w{i:04d}"] = w["speech_frac"]
    untr = set(a.untranscribed.split(","))

    # Pick the PSEUDO windows. `fail` counts, per reason, the windows that were turned down.
    fail = collections.Counter()
    pseudo = []
    for l in open(os.path.join(W, "hyps_p1.jsonl")):
        h = json.loads(l)
        s, e, rec = h["start"], h["end"], h["rec"]
        dur = e - s

        # Skip windows that share more than 0.5 s with kept transcript clips, and windows under 5 s.
        ov = sum(max(0.0, min(e, b) - max(s, a_)) for a_, b in kept_iv.get(rec, []))
        if ov > 0.5:
            fail["overlaps_gold_silver_mmsonly"] += 1
            continue
        if dur < 5.0:
            fail["shorter_than_5s"] += 1
            continue

        # Sanity filters on the recogniser output; the first one that fires is the recorded reason:
        # fewer than two words, under 30 % speech frames, a text compression ratio above 2.2 (very
        # repetitive text), a repetition loop, a decode score under the calibrated floor, or a
        # speaking rate outside the calibrated band.
        txt = official_normalize(h["text"] or "").strip()
        words = cer_form(txt).split()
        chars = len("".join(words))
        why = None
        if len(words) < 2:
            why = "empty_or_1_word"
        elif speech.get(h["id"], 1.0) < 0.3:
            why = "low_speech_fraction"
        elif (h.get("cr") or 0) > 2.2:
            why = "compression_ratio_gt_2.2"
        elif loop_sig(words):
            why = "repetition_loop"
        elif h.get("score") is not None and h["score"] < score_min:
            why = "low_confidence"
        elif not (rate_lo <= chars / dur <= rate_hi):
            why = "char_rate_outside_gold_band"
        if why:
            fail[why] += 1
            continue

        # Why is there no accepted transcript here? Either the recording has no transcript at all, or a
        # transcript clip overlaps the window but was rejected, or no transcript clip covers this stretch.
        ovc = [t for a_, b, t in cand_iv.get(rec, []) if min(e, b) - max(s, a_) > 0.5]
        reason = "untranscribed_recording" if rec in untr else (
            "transcript_disagrees" if ovc else "no_transcript_coverage")
        pseudo.append({
            "id": h["id"].replace("_w", "_p"),
            "rec": rec,
            "start": s,
            "end": e,
            "dur": round(dur, 3),
            "label": txt,
            "tier": "PSEUDO",
            "source": "recogniser_pass1",
            "reason": reason,
            "hyp_score": h.get("score"),
            "hyp_cr": h.get("cr"),
            "char_rate": round(chars / dur, 2)
        })

    # Row-level output: the thresholds in use, then every transcript clip and every PSEUDO window.
    allrows = rows + pseudo
    json.dump(
        {
            "thresholds": {
                "mms_bar": MMS_BAR,
                "cer_gold": CER_GOLD,
                "cer_silver": CER_SILVER,
                "pseudo_score_min_verified_windows_p5": score_min,
                "pseudo_char_rate_band_verified_windows_p1_p99": [rate_lo, rate_hi],
                "pseudo_calibration_windows": n_cal
            },
            "rows": allrows
        },
        open(os.path.join(a.out, "tiers.private.json"), "w"),
        ensure_ascii=False)

    # Aggregate report. It starts with the thresholds: the fixed MMS bar (its key name refers to the
    # earlier alignment it was taken from) next to the rotation-null percentiles of this run.
    agg = {
        "thresholds": {
            "mms_bar_D450_null_p99": MMS_BAR,
            "new_procedure_null_percentiles": nullS["percentiles"],
            "cer_gold": CER_GOLD,
            "cer_silver": CER_SILVER,
            "pseudo_score_min": round(score_min, 4),
            "pseudo_calibration_windows": n_cal,
            "pseudo_char_rate_band": [round(rate_lo, 2), round(rate_hi, 2)]
        }
    }

    # Clips and hours per tier: for each recording, then overall.
    per = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0.0]))
    for r in allrows:
        per[r["rec"]][r["tier"]][0] += 1
        per[r["rec"]][r["tier"]][1] += r["dur"]
    agg["per_recording"] = {
        rec: {t: {"clips": v[0], "hours": round(v[1] / 3600, 3)} for t, v in d.items()}
        for rec, d in sorted(per.items())
    }
    tot = collections.defaultdict(lambda: [0, 0.0])
    for r in allrows:
        tot[r["tier"]][0] += 1
        tot[r["tier"]][1] += r["dur"]
    agg["totals"] = {t: {"clips": v[0], "hours": round(v[1] / 3600, 3)} for t, v in tot.items()}

    # How the two checks relate on the transcript clips: CER histograms (all clips, then split at the
    # MMS bar), the median unfolded and folded CER, and a histogram of the MMS scores.
    cv = [r["cer"] for r in rows if r["cer"] is not None]
    edges = [0, .05, .10, .15, .20, .25, .30, .40, .50, .75, 1.0, 10.0]
    agg["cer_hist_all_transcript_clips"] = hist(cv, edges)
    agg["cer_hist_mms_above_bar"] = hist(
        [r["cer"] for r in rows if r["cer"] is not None and r["mms"] >= MMS_BAR], edges)
    agg["cer_hist_mms_below_bar"] = hist(
        [r["cer"] for r in rows if r["cer"] is not None and r["mms"] < MMS_BAR], edges)
    agg["cer_raw_vs_folded_median"] = [
        round(float(np.median([r["cer_raw"] for r in rows if r["cer_raw"] is not None])), 4),
        round(float(np.median(cv)), 4)
    ]
    agg["mms_hist_transcript_clips"] = hist(
        [r["mms"] for r in rows], [-8, -4, -3, -2.534, -2, -1.793, -1.5, -1, 0])
    agg["transcript_clip_count"] = len(rows)
    agg["transcript_clip_hours"] = round(sum(r["dur"] for r in rows) / 3600, 3)

    # The PSEUDO side: how many windows each filter turned down, and the hours of PSEUDO rows split by
    # the reason they have no accepted transcript.
    agg["pseudo_rejections"] = dict(fail)
    agg["pseudo_reason_hours"] = {}
    for r in pseudo:
        agg["pseudo_reason_hours"][r["reason"]] = round(
            agg["pseudo_reason_hours"].get(r["reason"], 0) + r["dur"] / 3600, 3)

    def qs(v):
        """The 10th, 25th, 50th, 75th and 90th percentile of the values that are not None (None if none)."""
        v = [x for x in v if x is not None]
        return [round(float(np.percentile(v, q)), 3) for q in (10, 25, 50, 75, 90)] if v else None

    # Per tier: quantiles of the two word-level measures and of the two CER variants (pass-1 slice next
    # to the hypothesis in use), the mean `b_agree_frac`, and clip-length quantiles. `b_agree_frac` is set
    # by make_clips.py: the share of a clip's matched words that anchor.py, which times the transcript
    # words through the recogniser's text, places within 2 s of the forced alignment.
    agg["hyp_word_precision_q10_25_50_75_90_by_tier"] = {
        t: qs([r["hyp_word_precision"] for r in rows if r["tier"] == t])
        for t in ("GOLD", "SILVER", "MMS_ONLY", "REJECT")
    }
    agg["label_word_recall_q10_25_50_75_90_by_tier"] = {
        t: qs([r["label_word_recall"] for r in rows if r["tier"] == t])
        for t in ("GOLD", "SILVER", "MMS_ONLY", "REJECT")
    }
    agg["cer_p1slice_vs_exact_median_by_tier"] = {
        t: [
            qs([r["cer_p1slice"] for r in rows if r["tier"] == t]),
            qs([r["cer"] for r in rows if r["tier"] == t])
        ]
        for t in ("GOLD", "SILVER", "MMS_ONLY", "REJECT")
    }
    agg["b_agree_frac_by_tier"] = {
        t: round(float(np.mean([r["b_agree_frac"] for r in rows if r["tier"] == t])), 3)
        for t in ("GOLD", "SILVER", "MMS_ONLY", "REJECT")
        if any(r["tier"] == t for r in rows)
    }
    agg["clip_len_q_by_tier"] = {
        t: [
            round(float(np.percentile([r["dur"] for r in allrows if r["tier"] == t], q)), 1)
            for q in (0, 10, 50, 90, 100)
        ]
        for t in tot
    }

    # Save the full report and print its main parts.
    json.dump(agg, open(os.path.join(a.out, "tiering_aggregate.json"), "w"), indent=1)
    print(json.dumps(
        {
            k: agg[k]
            for k in (
                "thresholds", "totals", "cer_hist_all_transcript_clips", "cer_raw_vs_folded_median",
                "pseudo_rejections", "pseudo_reason_hours", "b_agree_frac_by_tier", "clip_len_q_by_tier")
        },
        indent=1))


if __name__ == "__main__":
    main()
