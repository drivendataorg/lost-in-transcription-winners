"""WER exactly as the platform computes it (jiwer corpus WER after official normalisation).

Implemented without jiwer/pandas so it runs where those imports are blocked; ``tests``
check equality against jiwer when jiwer is importable.
"""

from __future__ import annotations

from collections.abc import Sequence

from .textnorm import official_normalize


def _edit_distance(ref: list[str], hyp: list[str]) -> int:
    if not ref:
        return len(hyp)
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def corpus_wer(refs: Sequence[str], hyps: Sequence[str], normalize: bool = True) -> dict:
    """Return dict(wer, errors, ref_words, n). Mirrors jiwer.wer(list, list)."""
    assert len(refs) == len(hyps)
    errors = words = 0
    for r, h in zip(refs, hyps):
        if normalize:
            r, h = official_normalize(r or ""), official_normalize(h or "")
        rt, ht = r.split(), h.split()
        errors += _edit_distance(rt, ht)
        words += len(rt)
    return {"wer": errors / max(words, 1), "errors": errors, "ref_words": words, "n": len(refs)}


def corpus_cer(refs: Sequence[str], hyps: Sequence[str]) -> float:
    errors = chars = 0
    for r, h in zip(refs, hyps):
        # collapse whitespace: the official normaliser leaves edge/double spaces where it strips
        # punctuation, which would otherwise count as character errors (WER splits anyway)
        r, h = " ".join(official_normalize(r or "").split()), " ".join(official_normalize(h or "").split())
        errors += _edit_distance(list(r), list(h))
        chars += len(r)
    return errors / max(chars, 1)


def grouped_wer(refs, hyps, groups) -> dict[str, dict]:
    """WER per group label (e.g. language, speaker, convo) — aggregate numbers only."""
    out: dict[str, tuple[list, list]] = {}
    for r, h, g in zip(refs, hyps, groups):
        out.setdefault(str(g), ([], []))
        out[str(g)][0].append(r)
        out[str(g)][1].append(h)
    return {g: corpus_wer(rs, hs) for g, (rs, hs) in sorted(out.items())}
