# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Label audit: check training labels against a model's transcripts and write a cleaned manifest.

For every row of a training manifest, the script takes a model's transcript of the same clip and
computes its word error rate (WER) against the training label. Rows where the two disagree strongly
are treated as suspect labels. The script prints how the WERs are spread, saves the aggregate
figures, and writes a cleaned manifest without the worst rows. In the pipeline it turns the Jember
manifest from prepare_jember.py into jember_clean.tsv, which the training recipes (README,
section 4) use. For that run the transcripts came from one of our early fine-tunes (README,
section 3).

Reads, once per data set (--set name:manifest:preds[:clips_root], repeatable):
  manifest   TSV with a clip column (`clip`, else `audio_filename`) and a label column (`text`,
             `transcript` or `sentence`)
  preds      TSV with `clip` and `text` columns: the model's transcripts. Its clip values must
             equal the manifest's or end in the same file name, and the run stops if a manifest
             row has no prediction.
  The spec is split on ":", so the paths cannot contain a colon. clips_root is accepted but unused.

Writes:
  <clean-dir>/<name>_clean.tsv   the manifest without the dropped rows; all its columns are kept
  <out-csv>                      one row of aggregate statistics per set
  <clean-dir>/ALIVE              a marker file, only when the check described below passes

Run:
  python scripts/label_audit.py --set jember:work/jember_clips/manifest.tsv:/path/to/preds.tsv \
      --clean-dir work/label_audit --out-csv work/label_audit/label_audit.csv
  Defaults, both under the package root: --clean-dir work/label_audit and
  --out-csv paper/results/label_audit.csv. The script creates --clean-dir; the folder for
  --out-csv has to exist already.

Rules:
  * Drop rule: leave out the rows with a WER above 0.75, or the worst 5 % of the rows, whichever
    is fewer rows.
  * Go/no-go check: if at least 2 % of the rows of the set named "jember" have a WER above 0.75,
    the script prints "LANE R ALIVE" and writes the ALIVE marker; otherwise it prints "LANE R DEAD".
    "Lane R" is the label this experiment ran under; DEAD meant it would stop there.
"""

from __future__ import annotations
import argparse, csv, os, sys
from pathlib import Path
import jiwer, numpy as np

# text_norm.py lives in ../training, so that folder goes on the import path first.
# N normalises text the way the organizers' scoring script does. FD is the targeted diacritic
# folding: a few accented letters and curly quotes are mapped to plain ones.
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "training"))
from text_norm import normalize_text as N, fold_diacritics as FD


def per_utt(manifest: Path, preds: Path, clips_root: Path | None):
    """Score every manifest row against the model's transcript of the same clip.

    Returns (items, key). items holds one (manifest row, WER, number of label words) tuple per
    scored row; key is the name of the manifest's clip column. Label and transcript both go through
    the scorer's normalisation and the diacritic folding before they are compared. Rows whose label
    is empty after normalisation are not scored, so they do not reach the cleaned manifest either.
    clips_root is not used.
    """
    rows = list(csv.DictReader(open(manifest, newline="", encoding="utf-8"), delimiter="\t"))

    # Find the clip column and the label column of this manifest.
    key = "clip" if "clip" in rows[0] else "audio_filename"
    tcol = next(c for c in ("text", "transcript", "sentence") if c in rows[0])

    # The model's transcripts, keyed by clip. An empty or missing transcript is stored as "".
    # pseudo_label_local.py writes full paths, while the Jember manifest holds bare file names, so each
    # transcript is also stored under its file name.
    P = {}
    for r in csv.DictReader(open(preds, newline="", encoding="utf-8"), delimiter="\t"):
        P[r["clip"]] = r["text"] or ""
        P.setdefault(os.path.basename(r["clip"]), r["text"] or "")

    out = []
    missing = 0
    for r in rows:
        if r[key] not in P:
            missing += 1
            continue

        # ref = the training label, hyp = the model's transcript, w = the words of the label.
        ref = FD(N(r[tcol]).strip())
        hyp = FD(N(P[r[key]]).strip())
        w = ref.split()
        if not w:
            continue

        # e = word errors (substitutions + deletions + insertions). If the transcript is empty,
        # every word of the label counts as an error.
        e = (
            jiwer.process_words(ref, hyp).substitutions
            + jiwer.process_words(ref, hyp).deletions
            + jiwer.process_words(ref, hyp).insertions
        ) if hyp else len(w)
        out.append((r, e / len(w), len(w)))

    # Every manifest row needs a prediction; if any is missing, the run stops here.
    assert missing == 0, f"{missing} manifest rows without predictions (key misalignment)"
    return out, key


def main():
    """Audit each --set and write its cleaned manifest, then the summary CSV and the final check."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", required=True, help="name:manifest:preds[:clips_root]")
    ap.add_argument("--out-csv", type=Path, default=REPO / "paper/results/label_audit.csv")
    ap.add_argument("--clean-dir", type=Path, default=REPO / "work/label_audit")
    a = ap.parse_args()
    a.clean_dir.mkdir(parents=True, exist_ok=True)
    rows_out = []
    alive = False

    for spec in a.set:
        # Unpack name:manifest:preds[:clips_root].
        parts = spec.split(":")
        name, man, preds = parts[0], Path(parts[1]), Path(parts[2])
        root = Path(parts[3]) if len(parts) > 3 else None

        # w = the per-utterance WERs of this set, n = the number of scored rows.
        items, key = per_utt(man, preds, root)
        w = np.array([x[1] for x in items])
        n = len(w)

        # Share of the rows in each WER band, and above 0.5, 0.75 and 0.9.
        bins = {
            "0": float(np.mean(w == 0)),
            "(0,0.25]": float(np.mean((w > 0) & (w <= 0.25))),
            "(0.25,0.5]": float(np.mean((w > 0.25) & (w <= 0.5))),
            "(0.5,0.75]": float(np.mean((w > 0.5) & (w <= 0.75))),
            "(0.75,0.9]": float(np.mean((w > 0.75) & (w <= 0.9))),
            ">0.9": float(np.mean(w > 0.9))
        }
        s50, s75, s90 = float(np.mean(w > 0.5)), float(np.mean(w > 0.75)), float(np.mean(w > 0.9))

        # Corpus-level WER: the per-utterance WERs weighted by the number of label words.
        corpus = sum(x[1] * x[2] for x in items) / sum(x[2] for x in items)

        # Report the figures on screen and keep them for the summary CSV.
        print(
            f"{name:8} n={n} corpus_wer={corpus:.4f} median={np.median(w):.3f} share>0.5={s50:.4f} share>0.75={s75:.4f} share>0.9={s90:.4f} bins={ {k: round(v, 4) for k, v in bins.items()} }"
        )
        rows_out.append({
            "set": name,
            "n": n,
            "corpus_wer": round(corpus, 6),
            "median_utt_wer": round(float(np.median(w)), 6),
            "share_over_0.5": round(s50, 6),
            "share_over_0.75": round(s75, 6),
            "share_over_0.9": round(s90, 6),
            **{f"bin_{k}": round(v, 6) for k, v in bins.items()}
        })

        # Cleaned manifest: drop the rows above 0.75 or the top 5 % of the rows, whichever is
        # fewer. The rows are ranked by WER, highest first, and the first k are left out.
        k_tail = int(np.sum(w > 0.75))
        k_top5 = int(0.05 * n)
        k = min(k_tail, k_top5)
        order = np.argsort(-w)
        drop = set(order[:k].tolist())
        keep = [x[0] for i, x in enumerate(items) if i not in drop]
        with open(a.clean_dir / f"{name}_clean.tsv", "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(keep[0]), delimiter="\t")
            wr.writeheader()
            wr.writerows(keep)
        print(
            f"{name:8} cleaned manifest: dropped {k} rows (tail>0.75={k_tail}, top5%={k_top5}) -> {a.clean_dir / (name + '_clean.tsv')}"
        )
        rows_out[-1].update({"dropped_rows": k, "rows_over_0.75": k_tail})

        # Go/no-go check, on the set named "jember" only: at least 2 % of the rows above 0.75.
        if name == "jember" and s75 >= 0.02:
            alive = True

    # Save the aggregate figures, one row per set.
    with open(a.out_csv, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        wr.writeheader()
        wr.writerows(rows_out)

    # Print the outcome of the check and, if it passed, leave the ALIVE marker file.
    print(
        "LANE R",
        "ALIVE (>=2% of Jember rows above 0.75)" if alive else "DEAD (<2% of Jember rows above 0.75)"
    )
    (a.clean_dir / "ALIVE").write_text("1\n") if alive else None


if __name__ == "__main__":
    main()
