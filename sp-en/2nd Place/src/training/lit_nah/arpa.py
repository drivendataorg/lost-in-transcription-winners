#!/usr/bin/env python3
"""Pure-Python (stdlib only) ARPA n-gram LM builder with interpolated modified Kneser-Ney.

Intended as a drop-in replacement for KenLM's ``lmplz`` on machines where it
cannot be compiled (e.g. Windows), for small corpora (a few million tokens).
The resulting ARPA loads with ``kenlm.Model`` and therefore with
``pyctcdecode.build_ctcdecoder(labels, kenlm_model_path=...)``.

Smoothing follows Chen & Goodman (1998) / KenLM lmplz:
  * highest order uses raw counts, lower orders use continuation ("adjusted")
    counts N1+(. w), except n-grams starting with <s>, which keep raw counts;
  * three discounts per order D1, D2, D3+ from count-of-counts for counts 1 through 4 of the
    adjusted counts: Y = t1/(t1+2 t2), Dk = k - (k+1) Y t_{k+1}/t_k;
    if they are undefined/out of range the lmplz ``--discount_fallback``
    values (0.5, 1.0, 1.5) are substituted with a warning;
  * interpolation: p(w|h) = (a(hw) - D(a(hw))) / a(h.) + gamma(h) p(w|h'),
    gamma(h) = (D1 N1(h.) + D2 N2(h.) + D3 N3+(h.)) / a(h.);
  * unigrams are interpolated with the uniform distribution over the vocabulary
    (including <unk>, excluding <s>), so <unk> gets gamma/|V| when unseen.
  * the ARPA backoff weight of context h is gamma(h) (exact, since the stored
    probabilities are already interpolated).

Optional pruning of singleton n-grams (raw count after weighting == 1) for
orders > K (``--prune-singletons-above K``, K >= 2).  Pruned n-grams that are
a prefix or suffix of a kept higher-order n-gram are retained (so the ARPA stays
consistent), and backoff weights are renormalised so every conditional
distribution still sums to one.

Corpus weighting: every input file may carry an integer weight
(``--input path:3``), which is exactly equivalent to repeating the file 3 times.

Input format: one sentence per line, tokens separated by whitespace.  Empty
lines are skipped.  Literal "<s>"/"</s>" tokens are dropped; "<unk>" is kept
as the unknown word.

CLI:
  python build_arpa.py --order 4 --input a.txt:3 --input b.txt:1 --output lm.arpa \
      [--prune-singletons-above 2] [--vocab-min-count 1]

Python:
  from build_arpa import build_arpa
  build_arpa([("hello world", 1), (["foo", "bar"], 3)], order=3, output="lm.arpa")

Binary models: the ``kenlm`` Python module can only *read* models; converting
ARPA to KenLM binary requires the compiled ``build_binary`` tool.  For small
corpora the ARPA file is small and loads in well under a second, so using the
ARPA directly with pyctcdecode is fine.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections.abc import Iterable, Iterator
from typing import TextIO

UNK, BOS, EOS = "<unk>", "<s>", "</s>"
UNK_ID, BOS_ID, EOS_ID = 0, 1, 2
FALLBACK_DISCOUNTS = (0.5, 1.0, 1.5)
LOG10_ZERO = -99.0

__all__ = ["build_arpa", "iter_weighted_files", "compute_model", "write_arpa"]


def _log(msg: str, verbose: bool) -> None:
    if verbose:
        print(msg, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------
# Input handling
# --------------------------------------------------------------------------

def _tokens(sentence: str | Iterable[str]) -> list[str]:
    toks = sentence.split() if isinstance(sentence, str) else list(sentence)
    return [t for t in toks if t != BOS and t != EOS]


def iter_weighted_files(specs: Iterable[str | tuple[str, int]],
                        encoding: str = "utf-8") -> Iterator[tuple[str, int]]:
    """Yield (line, weight) from ``path[:weight]`` specs (or (path, weight) tuples)."""
    for spec in specs:
        if isinstance(spec, tuple):
            path, weight = spec
        else:
            path, weight = _parse_input_spec(spec)
        with open(path, encoding=encoding) as fh:
            for line in fh:
                yield line, weight


def _parse_input_spec(spec: str) -> tuple[str, int]:
    # Split on the *last* colon only if what follows is an integer, so Windows
    # Drive-qualified paths are supported.
    head, sep, tail = spec.rpartition(":")
    if sep and tail.strip().isdigit() and head:
        w = int(tail)
        if w < 0:
            raise ValueError(f"negative weight in {spec!r}")
        return head, w
    return spec, 1


# --------------------------------------------------------------------------
# Core estimation
# --------------------------------------------------------------------------

class _Model:
    """Holds the estimated model: vocab, per-order {packed_key: (log10p, log10bow)}."""

    def __init__(self, order: int, vocab: list[str], bits: int):
        self.order = order
        self.vocab = vocab
        self.bits = bits
        self.prob: list[dict[int, float]] = [dict() for _ in range(order + 1)]  # index by n
        self.bow: list[dict[int, float]] = [dict() for _ in range(order + 1)]
        self.discounts: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * (order + 1)

    def unpack(self, key: int, n: int) -> list[int]:
        mask = (1 << self.bits) - 1
        out = [0] * n
        for i in range(n - 1, -1, -1):
            out[i] = key & mask
            key >>= self.bits
        return out


def _discounts(adj: dict[int, int], order: int, skip: int | None,
               verbose: bool) -> tuple[float, float, float]:
    t = [0, 0, 0, 0, 0]
    for k, c in adj.items():
        if k == skip:
            continue
        if 1 <= c <= 4:
            t[c] += 1
    try:
        y = t[1] / (t[1] + 2 * t[2])
        d = tuple(j - (j + 1) * y * t[j + 1] / t[j] for j in (1, 2, 3))
        if any(dj < 0.0 or dj > j for j, dj in zip((1, 2, 3), d, strict=True)) or d[0] == 0.0:
            raise ValueError
        return d  # type: ignore[return-value]
    except (ZeroDivisionError, ValueError):
        _log(f"WARNING: {order}-gram count-of-counts {t[1:]} give invalid discounts; "
             f"using fallback D1,D2,D3+={FALLBACK_DISCOUNTS}", True)
        return FALLBACK_DISCOUNTS


def compute_model(sentences: Iterable[tuple[str | Iterable[str], int]], order: int,
                  prune_singletons_above: int | None = None, vocab_min_count: int = 1,
                  verbose: bool = False) -> _Model:
    if not 1 <= order <= 6:
        raise ValueError("order must be in 1..6 (2..6 recommended)")
    if prune_singletons_above is not None and prune_singletons_above < 2:
        raise ValueError("prune_singletons_above must be >= 2 (unigrams/bigrams are never pruned)")
    t0 = time.time()

    # ---- pass 0: materialise token lists (needed for vocab min-count) --------
    sents: list[tuple[list[str], int]] = []
    wcount: dict[str, int] = {}
    for sent, w in sentences:
        w = int(w)
        if w <= 0:
            continue
        toks = _tokens(sent)
        if not toks:
            continue
        sents.append((toks, w))
        for tok in toks:
            wcount[tok] = wcount.get(tok, 0) + w

    vocab = [UNK, BOS, EOS]
    wid: dict[str, int] = {UNK: UNK_ID, BOS: BOS_ID, EOS: EOS_ID}
    for tok, c in wcount.items():
        if tok not in wid and c >= vocab_min_count:
            wid[tok] = len(vocab)
            vocab.append(tok)
    bits = max(2, (len(vocab) - 1).bit_length())
    model = _Model(order, vocab, bits)
    B = bits
    masks = [(1 << (B * n)) - 1 for n in range(order + 1)]  # masks[n] keeps last n words
    _log(f"{len(sents)} sentences, vocab {len(vocab)} (min count {vocab_min_count}), "
         f"{bits} bits/word", verbose)

    # ---- pass 1: raw n-gram counts (weighted) -----------------------------
    counts: list[dict[int, int]] = [dict() for _ in range(order + 1)]
    ntok = 0
    for toks, w in sents:
        ids = [BOS_ID] + [wid.get(t, UNK_ID) for t in toks] + [EOS_ID]
        ntok += w * (len(ids) - 1)
        L = len(ids)
        for j in range(1, L):  # position of last word; never predict <s>
            key = 0
            nmax = min(order, j + 1)
            for n in range(1, nmax + 1):
                key |= ids[j - n + 1] << (B * (n - 1))
                c = counts[n]
                c[key] = c.get(key, 0) + w
    # <s> unigram as context
    counts[1][BOS_ID] = counts[1].get(BOS_ID, 0) + sum(w for _, w in sents)
    counts[1].setdefault(UNK_ID, 0)
    _log(f"counted {ntok} tokens: " + ", ".join(f"{n}-grams={len(counts[n])}"
                                                   for n in range(1, order + 1))
         + f" ({time.time() - t0:.1f}s)", verbose)

    # ---- adjusted counts ----------------------------------------------------
    adj: list[dict[int, int]] = [dict() for _ in range(order + 1)]
    adj[order] = counts[order]
    for n in range(order - 1, 0, -1):
        a: dict[int, int] = {}
        m = masks[n]
        for key in counts[n + 1]:
            s = key & m
            a[s] = a.get(s, 0) + 1
        shift = B * (n - 1)
        for key, c in counts[n].items():
            if (key >> shift) == BOS_ID:
                a[key] = c  # n-grams starting with <s> keep raw counts
            # every other n-gram has >= 1 left extension, already in `a`
        if n == 1:
            a[BOS_ID] = counts[1][BOS_ID]
            a.setdefault(UNK_ID, 0)
        adj[n] = a

    # ---- discounts -----------------------------------------------------------
    for n in range(1, order + 1):
        model.discounts[n] = _discounts(adj[n], n, BOS_ID if n == 1 else None, verbose)
        _log(f"{n}-gram discounts D1={model.discounts[n][0]:.4f} "
             f"D2={model.discounts[n][1]:.4f} D3+={model.discounts[n][2]:.4f}", verbose)

    # ---- decide which n-grams to keep (pruning) ------------------------------
    pruning = prune_singletons_above is not None and order > prune_singletons_above
    keep: list[set[int] | None] = [None] * (order + 1)  # None = keep everything
    if pruning:
        need_prev: set[int] = set()
        for n in range(order, prune_singletons_above, -1):  # type: ignore[operator]
            kn = {k for k, c in counts[n].items() if c > 1}
            kn |= need_prev
            keep[n] = kn
            need_prev = set()
            m = masks[n - 1]
            for k in kn:
                need_prev.add(k >> B)   # prefix (context)
                need_prev.add(k & m)    # suffix (backoff target)
        # lower orders are all kept, so need_prev is automatically satisfied
        _log("after pruning: " + ", ".join(
            f"{n}-grams={len(keep[n]) if keep[n] is not None else len(counts[n])}"
            for n in range(1, order + 1)), verbose)

    # ---- unigram probabilities ---------------------------------------------
    D1, D2, D3 = model.discounts[1]
    a1 = adj[1]
    tot = n1 = n2 = n3 = 0
    for k, c in a1.items():
        if k == BOS_ID or c == 0:
            continue
        tot += c
        if c == 1:
            n1 += 1
        elif c == 2:
            n2 += 1
        else:
            n3 += 1
    gamma = (D1 * n1 + D2 * n2 + D3 * n3) / tot
    vsize = len(vocab) - 1  # includes <unk>, excludes <s>
    uni = gamma / vsize
    p1 = model.prob[1]
    for k in range(len(vocab)):
        if k == BOS_ID:
            continue
        c = a1.get(k, 0)
        d = 0.0 if c == 0 else (D1 if c == 1 else D2 if c == 2 else D3)
        p1[k] = (c - d) / tot + uni
    # linear-domain probability table for the order currently being built
    lin_prev: dict[int, float] = dict(p1)

    # score(w | suffix) in linear domain using orders < n (final model)
    def lower_prob(key: int, n: int) -> float:
        # key is an n-gram (n >= 1); returns P(last | first n-1 words) from final model
        # of orders <= n, backing off as needed.  Only used when pruning.
        bw = 1.0
        while n >= 1:
            p = lin[n].get(key)
            if p is not None:
                return bw * p
            if n == 1:
                return bw * p1[UNK_ID]  # should not happen
            bw *= lin_bow[n - 1].get(key >> B, 1.0)
            n -= 1
            key &= masks[n]
        return bw

    lin: list[dict[int, float]] = [dict() for _ in range(order + 1)]
    lin_bow: list[dict[int, float]] = [dict() for _ in range(order + 1)]
    lin[1] = lin_prev

    for n in range(2, order + 1):
        Dn1, Dn2, Dn3 = model.discounts[n]
        an = adj[n]
        # context statistics
        stats: dict[int, list] = {}
        for key, c in an.items():
            h = key >> B
            st = stats.get(h)
            if st is None:
                st = stats[h] = [0, 0, 0, 0]
            st[0] += c
            if c == 1:
                st[1] += 1
            elif c == 2:
                st[2] += 1
            else:
                st[3] += 1
        gam: dict[int, float] = {}
        inv: dict[int, float] = {}
        for h, (t, c1, c2, c3) in stats.items():
            inv[h] = 1.0 / t
            gam[h] = (Dn1 * c1 + Dn2 * c2 + Dn3 * c3) / t
        kn = keep[n]
        cur: dict[int, float] = {}
        mlow = masks[n - 1]
        prev = lin[n - 1]
        if kn is None and not pruning:
            for key, c in an.items():
                h = key >> B
                d = Dn1 if c == 1 else Dn2 if c == 2 else Dn3
                cur[key] = (c - d) * inv[h] + gam[h] * prev[key & mlow]
            lin_bow[n - 1] = gam
        else:
            # pruning active somewhere: use final lower-order model, renormalise bows
            sum_hi: dict[int, float] = {}
            sum_lo: dict[int, float] = {}
            items = an.items() if kn is None else ((k, an[k]) for k in kn)
            for key, c in items:
                h = key >> B
                d = Dn1 if c == 1 else Dn2 if c == 2 else Dn3
                plo = lower_prob(key & mlow, n - 1)
                p = (c - d) * inv[h] + gam[h] * plo
                cur[key] = p
                sum_hi[h] = sum_hi.get(h, 0.0) + p
                sum_lo[h] = sum_lo.get(h, 0.0) + plo
            bw: dict[int, float] = {}
            for h, shi in sum_hi.items():
                num = 1.0 - shi
                den = 1.0 - sum_lo[h]
                if num <= 1e-12 or den <= 1e-12:
                    bw[h] = gam[h]
                else:
                    bw[h] = num / den
            lin_bow[n - 1] = bw
        lin[n] = cur
        _log(f"{n}-grams: {len(cur)} probabilities ({time.time() - t0:.1f}s)", verbose)
        # free memory
        if n - 1 >= 1:
            counts[n - 1] = {}
            adj[n - 1] = {}

    # ---- convert to log10 ----------------------------------------------------
    log10 = math.log10
    for n in range(1, order + 1):
        model.prob[n] = {k: log10(p) for k, p in lin[n].items()}
        lin[n] = {}
        if n < order:
            model.bow[n] = {k: log10(b) for k, b in lin_bow[n].items() if b > 0}
    model.prob[1][BOS_ID] = LOG10_ZERO
    _log(f"estimation done ({time.time() - t0:.1f}s)", verbose)
    return model


def write_arpa(model: _Model, out: TextIO) -> None:
    order, vocab, B = model.order, model.vocab, model.bits
    mask = (1 << B) - 1
    out.write("\\data\\\n")
    for n in range(1, order + 1):
        out.write(f"ngram {n}={len(model.prob[n])}\n")
    for n in range(1, order + 1):
        out.write(f"\n\\{n}-grams:\n")
        bows = model.bow[n] if n < order else None
        shifts = [B * (n - 1 - i) for i in range(n)]
        lines = []
        for key in sorted(model.prob[n]):
            lp = model.prob[n][key]
            words = " ".join(vocab[(key >> s) & mask] for s in shifts)
            if bows is None:
                lines.append(f"{lp:.7g}\t{words}\n")
            else:
                lines.append(f"{lp:.7g}\t{words}\t{bows.get(key, 0.0):.7g}\n")
            if len(lines) >= 100000:
                out.writelines(lines)
                lines.clear()
        out.writelines(lines)
    out.write("\n\\end\\\n")


def build_arpa(sentences_iter_with_weights: Iterable[tuple[str | Iterable[str], int]],
               order: int, output: str | None = None, *,
               prune_singletons_above: int | None = None, vocab_min_count: int = 1,
               verbose: bool = False) -> _Model:
    """Estimate an interpolated modified-KN model and (optionally) write it as ARPA.

    ``sentences_iter_with_weights`` yields ``(sentence, weight)`` where sentence is a
    whitespace-tokenised string or a list of tokens and weight a non-negative int
    (equivalent to repeating the sentence ``weight`` times).  Returns the model.
    """
    model = compute_model(sentences_iter_with_weights, order,
                          prune_singletons_above=prune_singletons_above,
                          vocab_min_count=vocab_min_count, verbose=verbose)
    if output is not None:
        with open(output, "w", encoding="utf-8", newline="\n") as fh:
            write_arpa(model, fh)
        _log(f"wrote {output}", verbose)
    return model


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--order", type=int, required=True, help="n-gram order (2..6)")
    ap.add_argument("--input", action="append", required=True,
                    help="text file, one sentence per line, optionally PATH:WEIGHT "
                         "(integer replication factor). May be repeated.")
    ap.add_argument("--output", required=True, help="output ARPA path")
    ap.add_argument("--prune-singletons-above", type=int, default=None, metavar="K",
                    help="drop n-grams with count 1 for orders > K (K >= 2)")
    ap.add_argument("--vocab-min-count", type=int, default=1,
                    help="words with (weighted) count below this map to <unk>")
    ap.add_argument("--encoding", default="utf-8")
    ap.add_argument("-q", "--quiet", action="store_true")
    args = ap.parse_args(argv)
    build_arpa(iter_weighted_files(args.input, encoding=args.encoding), args.order,
               args.output, prune_singletons_above=args.prune_singletons_above,
               vocab_min_count=args.vocab_min_count, verbose=not args.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
