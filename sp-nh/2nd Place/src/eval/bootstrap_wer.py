"""Per-variety stratified bootstrap confidence intervals for reweighted WER.

Source: competition code, originally `src/eval/bootstrap_wer.py`; logic unchanged (comments scrubbed, paths adapted to this archive).

Clip-level bootstrap of reweighted WER (per-variety resampling), and a paired test.

    python src/eval/bootstrap_wer.py A.csv [B.csv] [--col hypothesis] [--n 2000]

Prints A's reweighted WER with a 95 % interval; with B, the paired difference B - A with
its interval and the fraction of resamples where B is better. Resampling is within
variety so the true-mix weights stay fixed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import jiwer  # noqa: E402
import pandas as pd  # noqa: E402

import pipeline_lib as lib  # noqa: E402

SHARES = lib.TRUE_VARIETY_WORD_SHARE


def clip_stats(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Per clip: reference word count and word errors (S+D+I)."""
    out = []
    for r in df.itertuples():
        ref = lib.normalize_text(str(r.reference))
        hyp = lib.normalize_text(str(getattr(r, col)))
        n = len(ref.split())
        if n == 0:
            out.append((r.id, r.variety, 0, len(hyp.split())))
            continue
        m = jiwer.process_words(ref, hyp if hyp.strip() else "")
        out.append((r.id, r.variety, n, m.substitutions + m.deletions + m.insertions))
    return pd.DataFrame(out, columns=["id", "variety", "n", "err"]).set_index("id")


def rew(stats: pd.DataFrame, idx: dict) -> float:
    total = 0.0
    for v, w in SHARES.items():
        s = stats.loc[idx[v]]
        total += w * s.err.sum() / max(1, s.n.sum())
    return total / sum(SHARES.values())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b", nargs="?")
    ap.add_argument("--col", default="hypothesis")
    ap.add_argument("--n", type=int, default=2000)
    args = ap.parse_args()
    a = clip_stats(pd.read_csv(args.a).fillna(""), args.col)
    b = clip_stats(pd.read_csv(args.b).fillna(""), args.col).loc[a.index] if args.b else None
    groups = {v: list(a.index[a.variety == v]) for v in SHARES}
    rng = np.random.default_rng(0)
    base = {v: groups[v] for v in SHARES}
    ra, rb, diff = [], [], []
    for _ in range(args.n):
        idx = {v: list(rng.choice(groups[v], size=len(groups[v]), replace=True)) for v in SHARES}
        ra.append(rew(a, idx))
        if b is not None:
            rb.append(rew(b, idx))
            diff.append(rb[-1] - ra[-1])
    lo, hi = np.percentile(ra, [2.5, 97.5])
    print(f"A {args.a}: rew {rew(a, base):.4f}  95% CI [{lo:.4f}, {hi:.4f}]")
    if b is not None:
        lo, hi = np.percentile(diff, [2.5, 97.5])
        print(f"B {args.b}: rew {rew(b, base):.4f}")
        print(f"B - A = {rew(b, base) - rew(a, base):+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  "
              f"P(B better) = {np.mean(np.array(diff) < 0):.3f}")


if __name__ == "__main__":
    main()
