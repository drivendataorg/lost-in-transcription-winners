"""Pivot-based word-level ROVER (used by scripts/rover_spen.py and copied into the sp-en submission).

The pivot is the medoid hypothesis (smallest weighted word edit distance to the others, on official-normalised
tokens, case-insensitive). Other hypotheses are aligned to it; weighted votes decide each pivot slot and each gap.

With exactly TWO systems the result is always the normalised hypothesis of the higher-weight system (the first on
ties): the other can never outvote the pivot on a slot, a deletion or an insertion (> half the weight). A 2-system
ROVER therefore cannot show complementarity; use >= 3 systems or a per-clip selector (scripts/pair_oracle_spen.py
gives the oracle bound).
"""

from __future__ import annotations

from collections import defaultdict

try:
    from .textnorm import official_normalize
except ImportError:  # inside the submission zip (flat layout)
    from textnorm import official_normalize


def lev(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def align_to_pivot(p: list[str], h: list[str]):
    """Return (slot_tokens, gap_tokens): slot_tokens[i] = token aligned to pivot word i or None;
    gap_tokens[i] = list of inserted tokens before pivot word i (i == len(p) is the tail)."""
    n, m = len(p), len(h)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (p[i - 1].lower() != h[j - 1].lower()))
    slots: list[str | None] = [None] * n
    gaps: list[list[str]] = [[] for _ in range(n + 1)]
    i, j = n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (p[i - 1].lower() != h[j - 1].lower()):
            slots[i - 1] = h[j - 1]
            i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            i -= 1
        else:
            gaps[i].insert(0, h[j - 1])
            j -= 1
    return slots, gaps


def rover(hyps: list[str], weights: list[float]) -> str:
    toks = [official_normalize(h).split() for h in hyps]
    k = len(toks)
    cost = [sum(lev([t.lower() for t in toks[a]], [t.lower() for t in toks[b]]) * weights[b] for b in range(k) if b != a)
            for a in range(k)]
    piv = min(range(k), key=lambda a: (cost[a], -weights[a]))
    p = toks[piv]
    total = sum(weights)
    slot_votes = [defaultdict(float) for _ in p]
    gap_votes = [defaultdict(float) for _ in range(len(p) + 1)]
    for s in range(k):
        if s == piv:
            for i, t in enumerate(p):
                slot_votes[i][t] += weights[s]
            continue
        slots, gaps = align_to_pivot(p, toks[s])
        for i, t in enumerate(slots):
            slot_votes[i][t if t is not None else ""] += weights[s]
        for i, g in enumerate(gaps):
            if g:
                gap_votes[i][" ".join(g)] += weights[s]
    out: list[str] = []
    for i in range(len(p) + 1):
        if gap_votes[i]:
            best, w = max(gap_votes[i].items(), key=lambda x: x[1])
            if w > total / 2:
                out.extend(best.split())
        if i < len(p):
            best, _ = max(slot_votes[i].items(), key=lambda x: (x[1], x[0] == p[i]))
            if best:
                out.append(best)
    return " ".join(out)
