#!/usr/bin/env python
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Aligner (b) of the Errington transcript repair: match the recogniser's words to the transcript's words.

What it is for
    The pipeline places the transcript's words in time by two different routes.
    Aligner (a), in ctc_align.py, is acoustic: it force-aligns the whole transcript to the whole recording.
    Aligner (b), this script, works on text: it matches the recogniser's output (decode.py) to the
    transcript and gives each matched transcript word the time of the recogniser words it was matched with.
    Those times come only from the recogniser's own words (each window's hypothesis aligned inside its
    window by "ctc_align.py hyps"), never from aligner (a). The script then labels every transcript word
    by how far apart the two times are; make_clips.py reads these labels when it cuts candidate clips.

How the matching works
    Both texts are turned into "units": alignable subwords with light spelling folds (dh -> d, th -> t,
    apostrophes dropped).
    1. Anchors. An anchor is an n-gram of units that occurs exactly once in the transcript, exactly once
       in the recogniser output, and is the same in both. A longest-increasing-subsequence keeps the
       largest set of anchors that runs in the same order through both texts. Sizes are tried from
       5-grams downwards, and the first size that yields anchors is used. The gaps between those anchors
       are then searched in the same way with the shorter sizes (down to 2-grams); there an n-gram only
       has to be unique within its gap.
    2. Fill. Between anchors the units are aligned by edit distance. Equal units are matched; a
       one-for-one substitution is matched when the two units are at least 50 % similar in their characters.
       A gap of more than 400 units on either side is left unmatched.

What it records
    Per transcript word: its (b) time (the median time of the recogniser units matched to it, given when
    at least half of the word's units were matched), the matched fraction, and a class from comparing the
    (b) time with the centre of the word in aligner (a): "agree" (at most 1 s apart), "near" (at most
    2 s), "disagree" (more than 2 s) or "unmatched".
    Per recogniser window: the transcript span matched into it, and the character error rate (CER)
    between that span and the window's text (a DSAlign-style view).
    Mapping check: for every recording, the share of its recogniser 3-grams found in each transcript
    document. It shows whether the document each recording is paired with is also its best match.

Reads
    --text-dir DIR       doc*.tokens.json and rec*.transcript.json, from clean_transcripts.py
    --hypwords-dir DIR   <rec>.hypwords.json (recogniser word times), from "ctc_align.py hyps"
    --align-dir DIR      <rec>__<rec>__<variant>.json (aligner (a)), from "ctc_align.py transcript"
    --hyps FILE          recogniser output (JSONL), from decode.py
    --variant S|U        which aligner (a) run to compare with: S = stars at speaker turns (the default),
                         U = without

Writes (into --out)
    <rec>.anchor.json    {"rec", "n_anchors", "tokens": {token index: [(b) time, matched fraction, class]},
                         "windows": [{"win", "span", "cer"}, ...]}
    mapping_check.json   per recording: the mapped, the best and the second-best document, with scores
    summary.json         per recording and in total: shares of matched, agree, near and disagree words
    The console shows aggregates only: counts, shares and document indices.

How it is run
    anchor.py --text-dir text --hypwords-dir hypwords --align-dir align --hyps hyps_p1.jsonl --out anchors
              [--variant S]
"""
import argparse, collections, glob, json, os, sys
import numpy as np
from rapidfuzz.distance import Levenshtein

# common.py sits next to this script; make it importable from any working directory.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import cer_form_folded, cer


def fold_unit(s):
    """Light spelling folds used for matching: dh -> d, th -> t, apostrophes dropped."""
    return s.replace("dh", "d").replace("th", "t").replace("'", "")


def transcript_units(tokens):
    """Flatten transcript tokens into matching units.

    Returns (units, owner): units are the folded alignable subwords and owner[i] is the index of the token
    that units[i] comes from. A token that marks an unintelligible stretch, or has no alignable letters,
    contributes a single None, which no n-gram may contain.
    """
    units, owner = [], []
    for k, tok in enumerate(tokens):
        if tok.get("unk") or not tok.get("a"):
            units.append(None)
            owner.append(k)
            continue
        for sub in tok["a"]:
            u = fold_unit(sub)
            if u:
                units.append(u)
                owner.append(k)
    return units, owner


def unique_ngrams(units, n, lo, hi):
    """n-grams that occur exactly once in units[lo:hi], as {n-gram: start index}.

    n-grams that contain a None are skipped.
    """
    cnt, pos = collections.Counter(), {}
    for i in range(lo, hi - n + 1):
        g = tuple(units[i:i + n])
        if None in g:
            continue
        cnt[g] += 1
        pos[g] = i
    return {g: pos[g] for g, c in cnt.items() if c == 1}


def lis_chain(pairs):
    """Longest chain of candidate anchors that keeps the same order in both texts.

    pairs: list of (i, j) sorted by i, where i is a transcript position and j a recogniser position.
    Returns the longest sub-list that is strictly increasing in both i and j.
    """
    import bisect
    # tails[k] is the smallest j that ends a chain of length k + 1, tails_idx[k] the pair that ends it,
    # and prev[idx] the pair that comes before pairs[idx] in its chain.
    tails, tails_idx, prev = [], [], [-1] * len(pairs)
    for idx, (i, j) in enumerate(pairs):
        k = bisect.bisect_left(tails, j)
        # The chain is strict in i as well: the pairs are starts of unique n-grams, so no i occurs twice.
        if k == len(tails):
            tails.append(j)
            tails_idx.append(idx)
        else:
            tails[k] = j
            tails_idx[k] = idx
        prev[idx] = tails_idx[k - 1] if k > 0 else -1

    # Walk back from the end of the longest chain.
    out, idx = [], tails_idx[-1] if tails_idx else -1
    while idx >= 0:
        out.append(pairs[idx])
        idx = prev[idx]
    return out[::-1]


def anchors(Tu, Hu, tlo, thi, hlo, hhi, ns=(5, 4, 3, 2), depth=0):
    """Find anchors between the transcript units Tu[tlo:thi] and the recogniser units Hu[hlo:hhi].

    An anchor is an n-gram that occurs exactly once in each range and is the same in both. The sizes in `ns`
    are tried from longest to shortest. The first size that yields anchors is used, and the gaps between its
    anchors are searched again with the shorter sizes, at most 6 levels deep.
    Returns [(transcript index, recogniser index, n), ...] in increasing order.
    """
    for n in ns:
        if thi - tlo < n or hhi - hlo < n:
            continue

        # Candidates: n-grams that are unique on both sides and shared by both.
        uT = unique_ngrams(Tu, n, tlo, thi)
        uH = unique_ngrams(Hu, n, hlo, hhi)
        common = sorted((uT[g], uH[g], n) for g in uT.keys() & uH.keys())
        if not common:
            continue

        # Keep the longest set of candidates that runs in the same order through both texts,
        # then drop any anchor that overlaps its predecessor.
        chain = lis_chain([(i, j) for i, j, _ in common])
        clean, last_t, last_h = [], tlo - 1, hlo - 1
        for i, j in chain:
            if i > last_t and j > last_h:
                clean.append((i, j, n))
                last_t, last_h = i + n - 1, j + n - 1
        if not clean:
            continue

        # Refine: search the gap before each anchor, and the gap after the last one, with the shorter sizes.
        # A gap is searched only if both of its sides hold at least two units.
        res = []
        pt, ph = tlo, hlo
        smaller = tuple(m for m in ns if m < n) or (n,)
        for i, j, m in clean:
            if depth < 6 and i - pt >= 2 and j - ph >= 2 and smaller != (n,):
                res += anchors(Tu, Hu, pt, i, ph, j, smaller, depth + 1)
            res.append((i, j, m))
            pt, ph = i + m, j + m
        if depth < 6 and thi - pt >= 2 and hhi - ph >= 2 and smaller != (n,):
            res += anchors(Tu, Hu, pt, thi, ph, hhi, smaller, depth + 1)
        return res
    return []


def fill(Tu, Hu, anc, max_gap=400):
    """Extend the anchors to a unit-level mapping {transcript unit index: recogniser unit index}.

    Anchored units map exactly. Each gap between anchors is aligned with an edit distance over units: equal
    units are mapped, and one-for-one substitutions are mapped when the character similarity of the two
    units is at least 0.5. A gap longer than `max_gap` units on either side is left unmapped.
    """
    m = {}

    # Map the anchored units and note the gaps around them as (t_start, t_end, h_start, h_end).
    bounds = []
    prev_t, prev_h = 0, 0
    for i, j, n in anc:
        bounds.append((prev_t, i, prev_h, j))
        for d in range(n):
            m[i + d] = j + d
        prev_t, prev_h = i + n, j + n
    bounds.append((prev_t, len(Tu), prev_h, len(Hu)))

    from rapidfuzz.fuzz import ratio
    for t0, t1, h0, h1 in bounds:
        if t1 <= t0 or h1 <= h0 or (t1 - t0) > max_gap or (h1 - h0) > max_gap:
            continue
        # None units get a placeholder that is never mapped to a recogniser unit.
        a = [u if u is not None else "\u0000#" for u in Tu[t0:t1]]
        b = Hu[h0:h1]
        for tag, i1, i2, j1, j2 in Levenshtein.opcodes(a, b):
            if tag == "equal":
                for d in range(i2 - i1):
                    m[t0 + i1 + d] = h0 + j1 + d
            elif tag == "replace" and (i2 - i1) == (j2 - j1):
                for d in range(i2 - i1):
                    if a[i1 + d] != "\u0000#" and ratio(a[i1 + d], b[j1 + d]) >= 50:
                        m[t0 + i1 + d] = h0 + j1 + d
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text-dir", required=True)
    ap.add_argument("--hypwords-dir", required=True)
    ap.add_argument("--align-dir", required=True)
    ap.add_argument("--hyps", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", default="S")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # The recogniser's text for every window, used for the per-window CER further down.
    hyp_text = {}
    for l in open(a.hyps):
        h = json.loads(l)
        hyp_text[h["id"]] = h["text"]

    tot = collections.Counter()   # not used further down

    # --- Mapping check: is every recording paired with the right transcript document? ---
    # The set of unit 3-grams of every document.
    docs = {}
    for p in sorted(glob.glob(os.path.join(a.text_dir, "doc*.tokens.json"))):
        d = json.load(open(p))
        u, _ = transcript_units(d["tokens"])
        docs[d["docx_index"]] = set(tuple(u[i:i + 3]) for i in range(len(u) - 2) if None not in u[i:i + 3])

    # The mapping in use: the document(s) each recording's transcript was built from.
    mapping = {}
    for p in sorted(glob.glob(os.path.join(a.text_dir, "rec*.transcript.json"))):
        d = json.load(open(p))
        mapping[d["rec_index"]] = d["docx_indices"]

    # Score every recording against every document: the share of the recording's distinct recogniser
    # 3-grams that also occur in the document. Each row keeps the best and second-best document, the score
    # of the mapped document, and the median score of the documents that are not mapped to the recording.
    mat_rows = []
    for p in sorted(glob.glob(os.path.join(a.hypwords_dir, "rec*.hypwords.json"))):
        hw = json.load(open(p))
        rec = hw["rec"]
        ri = int(rec[3:])
        Hu = [fold_unit(w[1]) for win in hw["windows"] for w in win["words"]]
        hg = [tuple(Hu[i:i + 3]) for i in range(len(Hu) - 2)]
        hs = set(hg)
        scores = {di: (len(hs & g) / max(1, len(hs))) for di, g in docs.items()}
        best = sorted(scores.items(), key=lambda kv: -kv[1])
        mat_rows.append({
            "rec_index": ri,
            "mapped_docx": mapping.get(ri, []),
            "best_docx": best[0][0],
            "best": round(best[0][1], 4),
            "second_docx": best[1][0],
            "second": round(best[1][1], 4),
            "mapped_score": round(max([scores[d] for d in mapping.get(ri, [])] or [0.0]), 4),
            "median_other": round(
                float(np.median([v for k, v in scores.items() if k not in mapping.get(ri, [])])), 4
            ),
        })
    json.dump(mat_rows, open(os.path.join(a.out, "mapping_check.json"), "w"), indent=1)

    # --- Per recording: match the recogniser's words to the transcript's words ---
    agree_total = collections.Counter()
    summary = {}
    for p in sorted(glob.glob(os.path.join(a.text_dir, "rec*.transcript.json"))):
        d = json.load(open(p))
        ri = d["rec_index"]
        rec = f"rec{ri:02d}"

        # A recording needs both its recogniser word times and its aligner (a) file; otherwise it is skipped.
        hwp = os.path.join(a.hypwords_dir, rec + ".hypwords.json")
        alp = os.path.join(a.align_dir, f"{rec}__{rec}__{a.variant}.json")
        if not (os.path.exists(hwp) and os.path.exists(alp)):
            continue

        # Transcript units, and recogniser units with their centre time and the window they come from.
        tokens = d["tokens"]
        Tu, Towner = transcript_units(tokens)
        hw = json.load(open(hwp))
        Hu, Htime, Hwin = [], [], []
        for wi, win in enumerate(hw["windows"]):
            for w in win["words"]:
                u = fold_unit(w[1])
                if u:
                    Hu.append(u)
                    Htime.append(0.5 * (w[2] + w[3]))
                    Hwin.append(wi)

        # Anchors first, then the fill between them: m maps transcript units to recogniser units.
        anc = anchors(Tu, Hu, 0, len(Tu), 0, len(Hu))
        m = fill(Tu, Hu, anc)

        # Per transcript token: the times of the recogniser units that its own units were matched with.
        per_tok = collections.defaultdict(list)
        n_units = collections.Counter()
        for ti, k in enumerate(Towner):
            if Tu[ti] is None:
                continue
            n_units[k] += 1
            if ti in m:
                per_tok[k].append(Htime[m[ti]])

        # Aligner (a): the centre time of every word it placed.
        A = json.load(open(alp))
        a_centre = {w[0]: 0.5 * (w[1] + w[2]) for w in A["words"]}

        # Classify every word token. It gets a (b) time, the median of its matched times, when at least
        # half of its units were matched. That time is compared with aligner (a): "agree" within 1 s,
        # "near" within 2 s, "disagree" beyond. A word without a (b) time, or without an aligner (a) time
        # to compare with, stays "unmatched".
        out_tok = {}
        c = collections.Counter()
        for k in range(len(tokens)):
            if tokens[k].get("unk") or not tokens[k].get("a"):
                continue
            c["tokens"] += 1
            times = per_tok.get(k, [])
            frac = len(times) / max(1, n_units[k])
            tb = float(np.median(times)) if frac >= 0.5 else None
            cls = "unmatched"
            if tb is not None:
                c["matched_b"] += 1
                if k in a_centre:
                    dlt = abs(a_centre[k] - tb)
                    cls = "agree" if dlt <= 1.0 else ("near" if dlt <= 2.0 else "disagree")
                    c[cls] += 1
            out_tok[k] = [tb, round(frac, 3), cls]

        # Per-window view (DSAlign-style): the tokens whose matched units fall in each recogniser window.
        win_tok = collections.defaultdict(list)
        for ti, hj in m.items():
            if Tu[ti] is not None:
                win_tok[Hwin[hj]].append(Towner[ti])

        # For each window: the transcript span it covers (first to last matched token) and the CER between
        # that span and the window's recogniser text, both in the folded comparison form of common.py.
        wins = []
        for wi, win in enumerate(hw["windows"]):
            ks = win_tok.get(wi, [])
            if not ks:
                wins.append({"win": wi, "span": None, "cer": None})
                continue
            k0, k1 = min(ks), max(ks)
            ref = cer_form_folded(" ".join(
                tokens[k]["w"] for k in range(k0, k1 + 1) if not tokens[k].get("unk") and "w" in tokens[k]
            ))
            hyp = cer_form_folded(hyp_text.get(win["id"], ""))
            wins.append({"win": wi, "span": [k0, k1], "cer": cer(ref, hyp)})
        json.dump(
            {"rec": rec, "n_anchors": len(anc), "tokens": out_tok, "windows": wins},
            open(os.path.join(a.out, rec + ".anchor.json"), "w"),
        )

        # Summary of this recording, for summary.json and the console.
        agree_total.update(c)
        wc = [w["cer"] for w in wins if w["cer"] is not None]
        summary[rec] = {
            "anchors": len(anc),
            "tokens": c["tokens"],
            "matched": round(c["matched_b"] / max(1, c["tokens"]), 3),
            "agree": round(c["agree"] / max(1, c["matched_b"]), 3),
            "near": round(c["near"] / max(1, c["matched_b"]), 3),
            "disagree": round(c["disagree"] / max(1, c["matched_b"]), 3),
            "windows_with_span": len(wc),
            "windows": len(wins),
            "window_cer_median": round(float(np.median(wc)), 3) if wc else None,
        }
        print(
            f"{rec}: anchors {len(anc)}, tokens {c['tokens']}, "
            f"matched by (b) {c['matched_b']/max(1,c['tokens']):.3f}, "
            f"of matched: agree {c['agree']/max(1,c['matched_b']):.3f} "
            f"near {c['near']/max(1,c['matched_b']):.3f} "
            f"disagree {c['disagree']/max(1,c['matched_b']):.3f}; windows with span {len(wc)}/{len(wins)}, "
            f"window CER median {np.median(wc) if wc else float('nan'):.3f}",
            flush=True,
        )

    # --- Totals over all recordings ---
    c = agree_total
    summary["TOTAL"] = {
        "tokens": c["tokens"],
        "matched": round(c["matched_b"] / max(1, c["tokens"]), 3),
        "agree": round(c["agree"] / max(1, c["matched_b"]), 3),
        "near": round(c["near"] / max(1, c["matched_b"]), 3),
        "disagree": round(c["disagree"] / max(1, c["matched_b"]), 3),
    }
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(
        f"TOTAL tokens {c['tokens']}, matched by (b) {c['matched_b']/max(1,c['tokens']):.3f}, "
        f"agree {c['agree']/max(1,c['matched_b']):.3f}, "
        f"near {c['near']/max(1,c['matched_b']):.3f}, disagree {c['disagree']/max(1,c['matched_b']):.3f}"
    )

    # --- Mapping check, printed: how many recordings have their mapped document as the best match ---
    ok = sum(1 for r in mat_rows if r["mapped_docx"] and r["best_docx"] in r["mapped_docx"])
    print(
        f"MAPPING CHECK: {ok}/{sum(1 for r in mat_rows if r['mapped_docx'])} transcribed recordings "
        f"have their mapped document as the best 3-gram match"
    )
    for r in mat_rows:
        print(
            f"  rec{r['rec_index']:02d} mapped={r['mapped_docx']} best={r['best_docx']} ({r['best']:.3f}) "
            f"second={r['second_docx']} ({r['second']:.3f}) mapped_score={r['mapped_score']:.3f} "
            f"median_other={r['median_other']:.3f}"
        )


if __name__ == "__main__":
    main()
