"""Word-level confusion-network fusion for the sp-en submission: an exact port of the inference part of
C:/repos/lit-shared/cn_fusion.py (lev_ops + Utt + Utt.fuse), numpy only, no fitting.

The pivot is the ROVER3 1-best; every member hypothesis (1-best) is aligned to it by Levenshtein on official-normalised
tokens; a pivot word is replaced/deleted, or a word inserted, only if the best alternative beats the pivot's choice by
margin * sum(w) (keep-baseline). Parameters are frozen (artifacts/cn_fusion/prereg/a_lite_frozen.json) and come from
sub_config.json. The only change vs cn_fusion.py is a row-vectorised DP in lev_ops that fills the SAME integer matrix
(d[i, j] = min_k<=j (t[k] + j - k), with t the diagonal/vertical candidates), followed by the identical backtrace, so
alignments and outputs are identical (checked by scripts/test_cn_fuse_parity.py). Each clip is fused independently.
"""

from __future__ import annotations

import numpy as np

try:
    from textnorm import official_normalize
except ImportError:  # repo layout (tests)
    from lit_nah.textnorm import official_normalize


def _dp(a: list[str], b: list[str]) -> np.ndarray:
    n, m = len(a), len(b)
    vocab: dict[str, int] = {}
    ai = np.array([vocab.setdefault(w, len(vocab)) for w in a], dtype=np.int64)
    bi = np.array([vocab.setdefault(w, len(vocab)) for w in b], dtype=np.int64)
    d = np.zeros((n + 1, m + 1), dtype=np.int64)
    d[0, :] = np.arange(m + 1)
    ar = np.arange(m + 1)
    for i in range(1, n + 1):
        t = np.empty(m + 1, dtype=np.int64)
        t[0] = i
        if m:
            t[1:] = np.minimum(d[i - 1, 1:] + 1, d[i - 1, :-1] + (bi != ai[i - 1]))
        d[i] = np.minimum.accumulate(t - ar) + ar
    return d


def lev_ops(a: list[str], b: list[str]) -> list[tuple[str, int, int]]:
    n, m = len(a), len(b)
    d = _dp(a, b)
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (a[i - 1] != b[j - 1]):
            ops.append(("M" if a[i - 1] == b[j - 1] else "S", i - 1, j - 1)); i -= 1; j -= 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            ops.append(("D", i - 1, -1)); i -= 1
        else:
            ops.append(("I", i, j - 1)); j -= 1
    return ops[::-1]


class Utt:
    """Pre-aligned contributions for one utterance (identical to cn_fusion.Utt)."""

    def __init__(self, pivot: list[str], systems: dict[str, list[tuple[list[str], float]]]):
        self.pivot = pivot
        self.contrib: dict[str, list[tuple[float, list[tuple[tuple, str]]]]] = {}
        self.ins_keys: set[tuple] = set()
        for s, nb in systems.items():
            rows = []
            for toks, score in nb:
                cells = []
                runs: dict[int, list[str]] = {}
                for op, i, j in lev_ops(pivot, toks):
                    if op in ("M", "S"):
                        cells.append((("p", i), toks[j]))
                    elif op == "D":
                        cells.append((("p", i), ""))
                    else:
                        runs.setdefault(i, []).append(toks[j])
                for i, ws in runs.items():
                    for k, w in enumerate(ws):
                        cells.append((("i", i, k), w))
                        self.ins_keys.add(("i", i, k))
                rows.append((score, cells))
            self.contrib[s] = rows

    def fuse(self, pivot_sys: str, T: dict, W: dict, margin: float, use: set) -> list[str]:
        S: dict[tuple, dict[str, float]] = {}
        wsum = 0.0
        for s, rows in self.contrib.items():
            if s not in use:
                continue
            w = 1.0 if s == pivot_sys else W.get(s, 1.0)
            if w <= 0:
                continue
            wsum += w
            sc = np.array([r[0] for r in rows], dtype=np.float64)
            if len(sc) == 1 or not np.all(np.isfinite(sc)):
                p = np.full(len(sc), 1.0 / len(sc))
            else:
                z = (sc - sc.max()) / max(T.get(s, 1.0), 1e-6)
                p = np.exp(z); p /= p.sum()
            for pj, (_, cells) in zip(p, rows):
                for key, word in cells:
                    S.setdefault(key, {})
                    S[key][word] = S[key].get(word, 0.0) + w * pj
        out: list[str] = []
        thr = margin * wsum
        for i in range(len(self.pivot) + 1):
            k = 0
            while ("i", i, k) in self.ins_keys:
                d = S.get(("i", i, k), {})
                if d:
                    word, sc = max(d.items(), key=lambda kv: kv[1])
                    eps = wsum - sum(d.values())
                    if sc - eps > thr:
                        out.append(word)
                k += 1
            if i < len(self.pivot):
                d = S.get(("p", i), {})
                keep = self.pivot[i]
                cur = d.get(keep, 0.0)
                alt, asc = max(((w_, v) for w_, v in d.items() if w_ != keep), key=lambda kv: kv[1], default=(None, -1.0))
                choice = alt if (alt is not None and asc - cur > thr) else keep
                if choice:
                    out.append(choice)
        return out


def fuse_clip(pivot_text: str, member_texts: dict[str, str], params: dict, pivot_name: str = "rover3") -> str:
    """One clip: pivot = ROVER3 1-best text, members = {name: 1-best text}; returns the fused normalised text.
    Tokens are official-normalised exactly as cn_fusion.load_sys does (1-best -> score 0.0)."""
    systems = {pivot_name: [(official_normalize(pivot_text).split(), 0.0)]}
    for name, text in member_texts.items():
        systems[name] = [(official_normalize(text or "").split(), 0.0)]
    u = Utt(systems[pivot_name][0][0], systems)
    return " ".join(u.fuse(pivot_name, params["T"], params["W"], float(params["margin"]), set(systems)))
