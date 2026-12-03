"""Paired, stratified bootstrap between two prediction CSVs: delta, 95% CI, P(better).

Source: competition code, originally `src/eval/paired_csv_bootstrap.py`; logic unchanged (comments scrubbed, paths adapted to this archive).

Paired, per-variety stratified bootstrap of reweighted WER: candidate CSVs vs a base CSV
(same clips; columns id, variety, reference, hypothesis).

    python src/eval/paired_csv_bootstrap.py BASE.csv CAND1.csv [CAND2.csv ...]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import pipeline_lib as lib  # noqa: E402

SHARES = lib.TRUE_VARIETY_WORD_SHARE


def errs(path: str) -> tuple[dict, dict]:
    d = pd.read_csv(path).fillna("")
    out = {}
    for i, r, h in zip(d["id"], d["reference"], d["hypothesis"]):
        rw, hw = lib.normalize_text(r).split(), lib.normalize_text(h).split()
        out[i] = (Levenshtein.distance(rw, hw), len(rw)) if rw else (len(hw), 0)
    return out, dict(zip(d["id"], d["variety"]))


def rew(e: dict, ids, var) -> float:
    t = 0.0
    for v, w in SHARES.items():
        t += w * sum(e[i][0] for i in ids if var[i] == v) / max(1, sum(e[i][1] for i in ids if var[i] == v))
    return t / sum(SHARES.values())


def main() -> None:
    base, var = errs(sys.argv[1])
    ids = sorted(base)
    groups = {v: [i for i in ids if var[i] == v] for v in SHARES}
    rng = np.random.default_rng(0)
    boots = [[i for v in SHARES for i in rng.choice(groups[v], len(groups[v]), replace=True)]
             for _ in range(2000)]
    b0 = np.array([rew(base, s, var) for s in boots])
    print(f"base {Path(sys.argv[1]).name}: {rew(base, ids, var):.4f}")
    for path in sys.argv[2:]:
        e, _ = errs(path)
        bk = np.array([rew(e, s, var) for s in boots]) - b0
        lo, hi = np.percentile(bk, [2.5, 97.5])
        per_v = {v: sum(e[i][0] for i in groups[v]) / sum(e[i][1] for i in groups[v]) for v in SHARES}
        changed = sum(e[i] != base[i] for i in ids)
        print(f"{Path(path).name:34s} {rew(e, ids, var):.4f}  Δ {rew(e, ids, var) - rew(base, ids, var):+.4f} "
              f"[{lo:+.4f},{hi:+.4f}] P(better) {np.mean(bk < 0):.2f}  clips changed {changed}  "
              + " ".join(f"{v} {x:.4f}" for v, x in per_v.items()))


if __name__ == "__main__":
    main()
