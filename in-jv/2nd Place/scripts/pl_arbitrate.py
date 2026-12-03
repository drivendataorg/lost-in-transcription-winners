#!/usr/bin/env python
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Compare the pseudo-labels (machine transcripts) of several models and score how well they agree.

Step 4 of the tier80c chain (scripts/build_injv_tier.sh). tier80c is the set of CC-BY (Creative
Commons Attribution) YouTube segments whose two pseudo-labels agree at 0.8 or more. Every input is
a clip<TAB>text TSV written by pseudo_label_local.py. One of them is the "pivot", the system the
others are compared with.

For every clip of the pivot file the script works out
  agree  1 minus the mean word error rate (WER) of the other systems against the pivot, never
         below 0. filter_tier.py filters on this number.
  text   the pivot's text after a majority vote on the stretches where the systems disagree.
         Each other system is word-aligned to the pivot with jiwer. A stretch of pivot words that
         some system words differently is a "span". A span takes the wording that at least two
         systems (the pivot included) share. If no two agree, it keeps the pivot's wording.
  spans  the number of such spans.

With a single other system, as in the tier80c chain, two votes for one wording are only possible
when the wordings are identical. The text column is then always the pivot's text, and the second
model supplies the agreement score.

All texts are normalised before they are compared, so the text column is in normalised form too.
--track chooses the normaliser. injv (the default, Indonesian-Javanese) loads
training/text_norm.py, our reimplementation of the normaliser in the organisers' scoring script.
The nahuatl and spen choices load the normalisers of the competition's other tracks: the modules
text_norm_nahuatl and text_norm_spen (the latter looked up in submission_src_spen/), which belong to
those tracks' code. The tier80c chain uses injv.

Reads   --pivot TSV, --others TSV [TSV ...] and, optionally, --refs TSV with reference transcripts.
Writes  --out TSV with the columns clip, text, agree, spans.
Prints  aggregates only: mean agreement, span counts, the number of clips at agreement >= 0.9,
        0.8, 0.7 and 0.6 and, with --refs, the label WER of the pivot text and of the voted text.

Usage: pl_arbitrate.py --track injv --pivot s42.tsv --others s1337.tsv --out labels.tsv [--refs refs.tsv]

On our machines this tool also had an optional arbitration step by a language model, off by default and
meant for the competition's other tracks. The tier80c chain did not use it, and this copy holds the
scoring and the vote.
"""
import argparse, csv, sys
from pathlib import Path
from pathlib import Path
import jiwer

# Make training/text_norm.py importable. The normaliser is chosen below, once --track is known.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

ap = argparse.ArgumentParser()
ap.add_argument("--pivot", required=True)
ap.add_argument("--others", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--refs", default=None)
ap.add_argument("--track", choices=["nahuatl", "spen", "injv"], default="injv",
                help="which scorer-parity normaliser to apply")
a = ap.parse_args()

# N(text) returns a transcript in the form the track's scorer compares ("scorer-parity").
if a.track == "nahuatl":
    from text_norm_nahuatl import normalize_text as N  # noqa: E402
elif a.track == "spen":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "submission_src_spen"))
    from text_norm_spen import normalize_text as N  # noqa: E402
else:
    from text_norm import normalize_text as N  # noqa: E402


def load(p):
    """Read a clip<TAB>text TSV into {clip: normalised text}. A missing text is treated as empty."""
    return {
        r["clip"]: N(r.get("text") or "")
        for r in csv.DictReader(open(p, newline="", encoding="utf-8"), delimiter="\t")
    }


# The pivot file decides which clips are processed. A system that has no row for a clip counts as
# an empty transcript there.
pivot = load(a.pivot)
others = [load(p) for p in a.others]
refs = load(a.refs) if a.refs else None
clips = list(pivot)


def spans_for(pivot_words, other_words):
    """Return {(start, end): text} for every stretch where the other system differs from the pivot.

    jiwer aligns the two word lists. (start, end) is the range of pivot words covered by one
    differing chunk (start == end for an insertion) and text is what the other system has there
    ("" for a deletion). Chunks where both systems agree are left out.
    """
    out = {}  # (start, end) -> other text
    if not pivot_words and not other_words:
        return out

    # An empty side is replaced by the placeholder token "<empty>" before the alignment.
    o = jiwer.process_words(" ".join(pivot_words) or "<empty>", " ".join(other_words) or "<empty>")
    for al in o.alignments[0]:
        if al.type == "equal":
            continue
        seg = " ".join(other_words[al.hyp_start_idx:al.hyp_end_idx])
        out[(al.ref_start_idx, al.ref_end_idx)] = seg
    return out


# Output rows, running totals for the summary, and the two label sets used by the --refs report.
rows_out = []
n_spans = n_major = 0
agree_sum = 0.0
labels = {"pivot": {}, "majority": {}}

for clip in clips:
    pw = pivot[clip].split()
    ows = [o.get(clip, "").split() for o in others]

    # An empty pivot text gives an empty label with agreement 0.
    if not pw:
        for k in labels:
            labels[k][clip] = ""
        rows_out.append((clip, "", 0.0, 0))
        continue

    # Agreement of this clip: 1 minus the mean WER of the other systems against the pivot,
    # floored at 0.
    wers = [jiwer.wer(" ".join(pw), " ".join(ow) or "<empty>") for ow in ows]
    agree = max(0.0, 1.0 - sum(wers) / len(wers))
    agree_sum += agree

    # Collect, for every other system, the stretches where it differs from the pivot.
    diffs = [spans_for(pw, ow) for ow in ows]
    # All span boundaries, sorted. This list is not read again below.
    cuts = sorted({s for d in diffs for (s, e) in d} | {e for d in diffs for (s, e) in d})

    # Mark every pivot position that some system words differently. An insertion has an empty
    # pivot range, so it marks the word it is inserted in front of. The extra slot at the end
    # takes insertions after the last word; the walk below stops before that slot.
    covered = [False] * (len(pw) + 1)
    for d in diffs:
        for (s, e) in d:
            for i in range(s, max(e, s + 1)):
                covered[min(i, len(pw))] = True

    # Merge neighbouring marked positions into maximal disagreement ranges.
    ranges = []
    i = 0
    while i < len(pw):
        if covered[i]:
            j = i
            while j < len(pw) and covered[j]:
                j += 1
            ranges.append((i, j))
            i = j
        else:
            i += 1

    # Vote on each range. The candidates are the pivot's wording and one wording per other system.
    maj_words = list(pw)
    offset_m = 0
    for (s, e) in ranges:
        n_spans += 1
        cands = [" ".join(pw[s:e])]
        for d, ow in zip(diffs, ows):
            # The other system's wording is the text of its own differing chunks that fall inside
            # [s, e). A system with no differing chunk there counts as agreeing with the pivot.
            parts = [txt for (cs, ce), txt in sorted(d.items()) if cs >= s and ce <= e]
            inside = " ".join(p for p in parts if p is not None).strip() if parts else " ".join(pw[s:e])
            cands.append(inside)

        # The most frequent wording wins if at least two systems share it (on a tie, the one
        # listed first). Otherwise the pivot's wording stays.
        votes = {}
        for c in cands:
            votes[c] = votes.get(c, 0) + 1
        best, cnt = max(votes.items(), key=lambda kv: kv[1])
        choice_m = best if cnt >= 2 else cands[0]
        if cnt >= 2:
            n_major += 1

        # Put the chosen wording into the output. The offset keeps later positions right when a
        # replacement has a different number of words than the range it replaces.
        maj_words[s + offset_m:e + offset_m] = choice_m.split()
        offset_m += len(choice_m.split()) - (e - s)

    labels["pivot"][clip] = " ".join(pw)
    labels["majority"][clip] = " ".join(maj_words)
    rows_out.append((clip, labels["majority"][clip], agree, len(ranges)))

# Write one row per clip: the voted text, the agreement score and the number of disagreement ranges.
with open(a.out, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(["clip", "text", "agree", "spans"])
    for clip, text, agree, spans in rows_out:
        w.writerow([clip, text, f"{agree:.3f}", spans])

# Summary: mean agreement over all clips, and how many non-empty clips each threshold would keep.
n = len(clips)
print(f"ARBITRATE {n} segments; mean agreement {agree_sum / max(n, 1):.3f}; disagreement spans {n_spans} "
      f"(majority-settled {n_major})")
for thr in (0.9, 0.8, 0.7, 0.6):
    kept = [r for r in rows_out if r[2] >= thr and r[1]]
    print(f"  keep agree>={thr}: {len(kept)} segments ({100 * len(kept) / max(n, 1):.1f}%)")

# Optional check against reference transcripts (--refs): the label WER of the pivot text and of the
# voted text over the clips that have a reference, then of the voted text on the clips each
# threshold would keep.
if refs:
    common = [c for c in clips if c in refs and refs[c]]
    R = [refs[c] for c in common]
    for k in ("pivot", "majority"):
        H = [labels[k].get(c, "") or "<empty>" for c in common]
        o = jiwer.process_words(R, H)
        print(f"LABEL WER {k:10s} {o.wer:.4f} (S {o.substitutions} D {o.deletions} I {o.insertions}) over {len(common)} refs")
    for thr in (0.9, 0.8, 0.7):
        keep = [c for c, t, ag, sp in rows_out if ag >= thr and c in refs and refs[c] and t]
        if keep:
            o = jiwer.process_words(
                [refs[c] for c in keep], [labels["majority"][c] or "<empty>" for c in keep]
            )
            print(f"LABEL WER majority on kept agree>={thr}: {o.wer:.4f} over {len(keep)} segments")
print("ARBITRATE DONE")
