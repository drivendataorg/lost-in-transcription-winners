#!/usr/bin/env python
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Candidate clips for the Errington transcript repair: cut the time-aligned transcript into 5-30 s pieces.

What it is for
    Aligner (a), in ctc_align.py, has given the transcript's words a start time, an end time and a score.
    This script groups consecutive words into candidate clips of 5 to about 30 s, cut at pauses. A clip's
    label is the transcript text of its words, passed through the competition scorer's text normaliser.

    The word sequence is first split into runs. A run ends at:
      * a stretch the transcript itself marks as unintelligible, a token with digits or without alignable
        letters, or a word that aligner (a) did not place;
      * a stretch of two or more words that aligner (b) (anchor.py, the route through the recogniser's
        text) puts more than 2 s away from aligner (a);
      * a gap between two words that is longer than 5 s, or that holds speech which is not in the
        transcript (MMS_FA, torchaudio's forced-alignment model, emits characters inside the gap), or
        a word that starts more than 50 ms before the previous one ends.
    Each run is then cut into clips by dynamic programming, which prefers cuts at long pauses and at
    the start of a speaker turn (see segment_run).

    The script also builds a null distribution of clip scores. The "rotation null" alignments pair each
    recording with another recording's transcript. Their word scores are chunked with the same word counts
    as the candidates, and the percentiles of the chunk means are stored.

Reads
    --text-dir DIR      rec*.transcript.json (the transcript tokens), from clean_transcripts.py
    --align-dir DIR     aligner (a) files from "ctc_align.py transcript": <rec>__<rec>__<variant>.json for
                        the clips, and the other *__<variant>.json files (the null pairs) for the null scores
    --anchor-dir DIR    <rec>.anchor.json, from anchor.py; a recording without one gets no (b) classes
    --windows-dir DIR   <rec>.windows.json, from windows.py; only the recording's duration is used
    --emis-dir DIR      <rec>.npy MMS_FA emissions, from mms_emit.py; used to count frames with speech
    --variant S|U       which aligner (a) run to use: S = stars at speaker turns (the default), U = without

Writes (into --out)
    candidates.json     one record per clip: id, recording, start and end in seconds, first and last token
                        index, word count, label, "mms" (mean aligner (a) word score) and "mms_p10" (the
                        10th percentile of the word scores), the share of words matched by aligner (b) and
                        the share of those within 2 s, speaker turns, acronyms, characters and characters
                        per second
    null_scores.json    how many null clip scores there are, and their 50th, 90th, 95th and 99th percentile
    The console shows aggregates only.

How it is run
    make_clips.py --text-dir text --align-dir align --anchor-dir anchors --windows-dir windows
                  --emis-dir emissions --out clips [--variant S]

    Next in run_alignment.sh: make_segments.py turns candidates.json into the segment list of the second
    recogniser pass (decode.py), and tiering.py reads both output files.
"""
import argparse, collections, glob, json, os, sys
import numpy as np

# common.py sits next to this script; make it importable from any working directory.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import official_normalize, cer_form

# Shortest and longest clip in seconds, measured as in segment_run.
MIN_LEN, MAX_LEN = 5.0, 29.5
HOP = 0.01   # not used in this script


def speech_frames(nonblank, t0, t1):
    """Number of 20 ms frames in [t0, t1) where the MMS_FA model's top class is a character, not the blank.

    In other words: how much speech the acoustic model hears in that stretch.
    """
    if t1 <= t0:
        return 0
    return int(nonblank[int(t0 / 0.02):int(t1 / 0.02)].sum())


def segment_run(run, words_s, words_e, turn_start):
    """Cut one run of consecutive words into clips by dynamic programming.

    run: the token indices of the run; words_s / words_e: start and end time of every token;
    turn_start: True where a token opens a new speaker turn.

    Every clip must last between MIN_LEN and MAX_LEN seconds, measured from the start of its first word to
    the end of its last word plus 0.3 s. Among all valid ways to cut the run, the one with the highest
    total value is chosen:
      * a cut inside the run earns the length of the pause it falls in (at most 1.5 s), plus 0.2 if a new
        speaker turn starts there, minus 0.3;
      * a clip shorter than 15 s costs 0.08 for every second it falls short.
    Returns the list of (i, j) index ranges into `run` (j exclusive), or None if no valid cut exists.
    """
    n = len(run)
    NEG = -1e18

    # best[j] is the best total value for the first j words; back[j] is where the last clip of it starts.
    best = [NEG] * (n + 1)
    back = [-1] * (n + 1)
    best[0] = 0.0

    def dur(i, j):
        return words_e[run[j - 1]] - words_s[run[i]] + 0.3

    def cut_score(j):
        # The two ends of the run cost nothing; an inner cut is scored by its pause and by whether a new
        # speaker turn starts there.
        if j == 0 or j == n:
            return 0.0
        g = words_s[run[j]] - words_e[run[j - 1]]
        return min(max(g, 0.0), 1.5) + (0.2 if turn_start[run[j]] else 0.0) - 0.3

    def seg_value(i, j):
        # A mild preference for clips of 15 s or more.
        return -0.08 * max(0.0, 15.0 - dur(i, j))

    for j in range(1, n + 1):
        # Try every start i for a clip made of words i .. j-1, shortest first, until the clip gets too long.
        for i in range(j - 1, -1, -1):
            d = dur(i, j)
            if d > MAX_LEN:
                break
            if d < MIN_LEN or best[i] == NEG:
                continue
            v = best[i] + cut_score(j) + seg_value(i, j)
            if v > best[j]:
                best[j], back[j] = v, i
    if best[n] == NEG:
        return None

    # Read the chosen cuts back from the end of the run.
    segs, j = [], n
    while j > 0:
        i = back[j]
        segs.append((i, j))
        j = i
    return segs[::-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text-dir", required=True)
    ap.add_argument("--align-dir", required=True)
    ap.add_argument("--anchor-dir", required=True)
    ap.add_argument("--windows-dir", required=True)
    ap.add_argument("--emis-dir", required=True)
    ap.add_argument("--variant", default="S")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # C counts why runs were ended, `lost` counts the words (and seconds) of runs that gave no clip, and
    # cands collects the clips.
    C = collections.Counter()
    cands = []
    lost = collections.Counter()

    for tp in sorted(glob.glob(os.path.join(a.text_dir, "rec*.transcript.json"))):
        T = json.load(open(tp))
        ri = T["rec_index"]
        rec = f"rec{ri:02d}"

        # --- Load what is known about this recording ---
        # Aligner (a): the recording aligned with its own transcript. A recording without it is skipped.
        alp = os.path.join(a.align_dir, f"{rec}__{rec}__{a.variant}.json")
        anp = os.path.join(a.anchor_dir, rec + ".anchor.json")
        if not os.path.exists(alp):
            continue
        tokens = T["tokens"]
        A = json.load(open(alp))
        n_rec = 0   # clip counter of this recording, used in the clip ids
        # Aligner (b): the per-token results of anchor.py, if there are any.
        anc = json.load(open(anp))["tokens"] if os.path.exists(anp) else {}
        # The recording's duration, from its windows file.
        W = json.load(open(os.path.join(a.windows_dir, rec + ".windows.json")))
        dur = W["dur"]
        # Per 20 ms frame: is the MMS_FA model's top class a character (True) or the blank (False)?
        nonblank = (np.load(os.path.join(a.emis_dir, rec + ".npy"), mmap_mode="r").argmax(1) != 0)

        # Start, end and score of every word from aligner (a), indexed by token; NaN where it has none.
        wmap = {w[0]: w for w in A["words"]}
        n = len(tokens)
        ws = np.full(n, np.nan)
        we = np.full(n, np.nan)
        wsc = np.full(n, np.nan)
        for k, w in wmap.items():
            ws[k], we[k], wsc[k] = w[1], w[2], w[3]
        # The agreement class of every word from aligner (b): agree, near, disagree or unmatched.
        cls = {int(k): v[2] for k, v in anc.items()}

        # --- Mark the stretches where the two aligners disagree ---
        # A stretch starts at a "disagree" word and runs on over "disagree" words and unintelligible
        # markers. It is marked when it holds at least two "disagree" words; a single one is let through.
        dis = np.zeros(n, bool)
        k = 0
        while k < n:
            if cls.get(k) == "disagree":
                j = k
                while j < n and (cls.get(j) == "disagree" or tokens[j].get("unk")):
                    j += 1
                if sum(1 for q in range(k, j) if cls.get(q) == "disagree") >= 2:
                    dis[k:j] = True
                k = j
            else:
                k += 1

        # Mark the first token of every speaker turn; segment_run gives a small bonus for cutting there.
        turn_start = np.zeros(n, bool)
        prev_t = None
        for k, t in enumerate(tokens):
            turn_start[k] = t.get("t") != prev_t
            prev_t = t.get("t")

        # --- Split the transcript into runs of consecutive usable words ---
        runs, cur = [], []

        def close():
            nonlocal cur
            if cur:
                runs.append(cur)
                cur = []

        for k, t in enumerate(tokens):
            # A token that cannot be part of a clip ends the current run: an unintelligible marker, a token
            # with digits or without alignable letters, a word without a time, or a marked disagreement.
            reason = None
            if t.get("unk"):
                reason = "unk"
            elif not t.get("a") or "digit" in t.get("f", []):
                reason = "digit"
            elif np.isnan(ws[k]):
                reason = "unaligned"
            elif dis[k]:
                reason = "b_disagree"
            if reason:
                C["break_" + reason] += 1
                close()
                continue

            # A usable word still opens a new run when the gap g to the previous word stands out: longer
            # than 5 s; longer than 0.6 s with 4 or more speech frames inside it (0.2 s away from either
            # word), which is counted as untranscribed speech; or negative by more than 50 ms.
            if cur:
                p = cur[-1]
                g = ws[k] - we[p]
                if g > 5.0:
                    C["break_gap_gt5s"] += 1
                    close()
                elif g > 0.6 and speech_frames(nonblank, we[p] + 0.2, ws[k] - 0.2) >= 4:
                    C["break_untranscribed_speech_in_gap"] += 1
                    close()
                elif g < -0.05:
                    C["break_overlap"] += 1
                    close()
            cur.append(k)
        close()

        # --- Cut every run into clips ---
        for run in runs:
            # A run shorter than the minimum clip length, or one with no valid cut, is counted as lost.
            span = we[run[-1]] - ws[run[0]] + 0.3
            if span < MIN_LEN:
                lost["run_shorter_than_5s_words"] += len(run)
                lost["run_shorter_than_5s_seconds"] += span
                continue
            segs = segment_run(run, ws, we, turn_start)
            if segs is None:
                lost["unsegmentable_words"] += len(run)
                continue

            for i, j in segs:
                ks = run[i:j]
                k0, k1 = ks[0], ks[-1]

                # Padding around the words. Towards a neighbouring word of the same run: half the gap to
                # that word, kept between 0.03 and 0.25 s. At an edge of the run: 0.25 s, or 0.05 s if the
                # acoustic model hears speech (2 or more frames) between 0.05 and 0.5 s outside the edge
                # word. The clip is the word span plus the two pads, kept inside the recording.
                prev_end = we[run[i - 1]] if i > 0 else None
                next_start = ws[run[j]] if j < len(run) else None

                def pad(gap_lo, gap_hi, outer):
                    if gap_lo is None:
                        # No gap start given: a fixed pad. Both calls below pass one, so this branch is
                        # not taken.
                        return 0.1 if outer else 0.25
                    return float(np.clip((gap_hi - gap_lo) / 2, 0.03, 0.25))

                edge_l = i == 0
                edge_r = j == len(run)
                pl = 0.25 if edge_l else pad(prev_end, ws[k0], False)
                pr = 0.25 if edge_r else pad(we[k1], next_start, False)
                if edge_l and speech_frames(nonblank, max(0, ws[k0] - 0.5), ws[k0] - 0.05) >= 2:
                    pl = 0.05
                if edge_r and speech_frames(nonblank, we[k1] + 0.05, min(dur, we[k1] + 0.5)) >= 2:
                    pr = 0.05
                s, e = max(0.0, ws[k0] - pl), min(dur, we[k1] + pr)

                # The label: the clip's transcript words, passed through the scorer's text normaliser.
                label = official_normalize(" ".join(tokens[q]["w"] for q in ks)).strip()

                # The clip record. "mms" is the mean of the aligner (a) word scores and "mms_p10" their
                # 10th percentile. "b_matched_frac" is the share of words that aligner (b) matched, and
                # "b_agree_frac" the share of those matched words that are within 2 s of aligner (a).
                sc = wsc[ks]
                ncls = collections.Counter(cls.get(q, "unmatched") for q in ks)
                matched = sum(v for kk, v in ncls.items() if kk != "unmatched")
                n_rec += 1
                c = {
                    "id": f"{rec}_c{n_rec:04d}",
                    "rec": rec,
                    "start": round(s, 3),
                    "end": round(e, 3),
                    "k0": int(k0),
                    "k1": int(k1),
                    "n_words": len(ks),
                    "label": label,
                    "mms": round(float(sc.mean()), 4),
                    "mms_p10": round(float(np.percentile(sc, 10)), 4),
                    "b_matched_frac": round(matched / len(ks), 3),
                    "b_agree_frac": round((ncls["agree"] + ncls["near"]) / max(1, matched), 3),
                    "turns": int(len({tokens[q]['t'] for q in ks})),
                    "acronyms": int(sum("acronym" in tokens[q].get("f", []) for q in ks)),
                    "chars": len(cer_form(label).replace(" ", "")),
                }
                c["char_rate"] = round(c["chars"] / max(1e-6, e - s), 2)
                cands.append(c)
    json.dump(cands, open(os.path.join(a.out, "candidates.json"), "w"))

    # --- Null calibration ---
    # The rotation-null files pair a recording with another recording's transcript (rec != text_rec).
    # Their consecutive word scores are cut into chunks whose sizes are the candidates' word counts, taken
    # in order, repeated as needed and started over for every file (30 words per chunk if there are no
    # candidates). The mean of each complete chunk is one null clip score.
    nw = [c["n_words"] for c in cands] or [30]
    null_scores, true_chunk = [], []   # true_chunk is not used
    for p in sorted(glob.glob(os.path.join(a.align_dir, f"*__{a.variant}.json"))):
        j = json.load(open(p))
        if j["rec"] == j["text_rec"]:
            continue
        sc = [w[3] for w in j["words"]]
        i = q = 0
        while i < len(sc):
            m = nw[q % len(nw)]
            q += 1
            if i + m <= len(sc):
                null_scores.append(float(np.mean(sc[i:i + m])))
            i += m
    ns = np.array(null_scores)
    thr = {p: float(np.percentile(ns, p)) for p in (50, 90, 95, 99)} if len(ns) else {}
    json.dump(
        {"variant": a.variant, "null_clip_scores_n": len(ns), "percentiles": thr},
        open(os.path.join(a.out, "null_scores.json"), "w"),
        indent=1,
    )

    # --- Console summary (aggregates only) ---
    # Clip count, hours and lengths; why runs were ended; what was lost; the null percentiles; and how many
    # candidates reach each score bar. The bars are two fixed reference values (-1.793 is, to three
    # decimals, the clip-score bar used in tiering.py) followed by the 95th and 99th percentile of the
    # null built above.
    d = np.array([c["end"] - c["start"] for c in cands])
    ms = np.array([c["mms"] for c in cands])
    print(
        f"candidates: {len(cands)} clips, {d.sum()/3600:.2f} h, "
        f"len p10/50/90 {np.percentile(d,10):.1f}/{np.percentile(d,50):.1f}/{np.percentile(d,90):.1f} s"
    )
    print("break reasons:", dict(C))
    print("lost:", {k: round(v, 1) for k, v in lost.items()})
    print(f"null clip scores n={len(ns)} percentiles: " + ", ".join(f"p{k}={v:.3f}" for k, v in thr.items()))
    for t in (-1.793, -2.534) + tuple(thr.get(p) for p in (95, 99) if p in thr):
        print(f"  candidates with mms >= {t:.3f}: {(ms >= t).sum()} clips, {d[ms >= t].sum()/3600:.2f} h")


if __name__ == "__main__":
    main()
