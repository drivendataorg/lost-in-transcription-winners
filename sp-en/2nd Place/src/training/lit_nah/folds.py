"""Deterministic grouped + stratified K-fold assignment and manifest row filters.

Groups (e.g. ``convo_id``) never straddle folds; within each stratum (majority
``language`` of the group) groups are dealt largest-first to the fold with the least
audio so far, so every fold gets a similar amount of each language. Ties are broken
by a seeded hash, so the assignment is identical on every machine/OS.
"""

from __future__ import annotations

import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path


def _h(s: str, seed: int) -> str:
    return hashlib.sha1(f"{seed}:{s}".encode("utf-8")).hexdigest()


def assign_folds(rows: list[dict], n_folds: int, group_col: str = "convo_id", strat_col: str = "language",
                 seed: int = 0) -> dict[str, int]:
    """Return ``{utt_id: fold}``. Rows with an empty group value form singleton groups."""
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        g = str(r.get(group_col) or "") or ("__utt__" + str(r["utt_id"]))
        groups[g].append(r)

    def size(rs):
        d = sum(float(r.get("duration") or 0.0) for r in rs)
        return d if d > 0 else float(len(rs))

    strata: dict[str, list[str]] = defaultdict(list)
    for g, rs in groups.items():
        lab = Counter(str(r.get(strat_col) or "") for r in rs).most_common()
        top = max(c for _, c in lab)
        strat = sorted(k for k, c in lab if c == top)[0]
        strata[strat].append(g)

    total = [0.0] * n_folds
    fold_of_group: dict[str, int] = {}
    for strat in sorted(strata):
        per = [0.0] * n_folds
        for g in sorted(strata[strat], key=lambda g: (-size(groups[g]), _h(g, seed))):
            f = min(range(n_folds), key=lambda k: (per[k], total[k], _h(f"{g}|{k}", seed)))
            fold_of_group[g] = f
            per[f] += size(groups[g])
            total[f] += size(groups[g])
    out = {}
    for g, rs in groups.items():
        for r in rs:
            out[str(r["utt_id"])] = fold_of_group[g]
    return out


def read_folds_csv(path: str | Path) -> dict[str, int]:
    with open(path, encoding="utf-8", newline="") as f:
        return {r["utt_id"]: int(r["fold"]) for r in csv.DictReader(f)}


def write_folds_csv(folds: dict[str, int], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["utt_id", "fold"])
        for u in sorted(folds):
            w.writerow([u, folds[u]])


def row_matches(row: dict, flt: dict | None) -> bool:
    """``flt``: ``{col: [allowed values]}`` or ``{col: value}``; a key ``"not"`` holds an
    exclusion filter with the same shape. Empty/None filter matches everything."""
    if not flt:
        return True
    for col, allowed in flt.items():
        if col == "not":
            if any(row_matches(row, {c: v}) for c, v in allowed.items()):
                return False
            continue
        vals = allowed if isinstance(allowed, (list, tuple, set)) else [allowed]
        if str(row.get(col, "")) not in {str(v) for v in vals}:
            return False
    return True


def parse_cli_filters(items: list[str] | None) -> dict:
    """``["split=train,dev", "language=nhi"]`` -> ``{"split": [...], "language": [...]}``."""
    out: dict = {}
    for it in items or []:
        k, _, v = it.partition("=")
        out[k.strip()] = [x for x in v.split(",") if x != ""]
    return out
