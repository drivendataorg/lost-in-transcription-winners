# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Memory-lean CTC forced alignment for whole recordings (helper module of the Errington transcript repair).

What it is for
    Forced alignment finds the audio frames at which each character of a known text is spoken. The acoustic
    model's output is a CTC (connectionist temporal classification) matrix: one row of log-probabilities per
    frame, one column per character, plus a "blank" column for frames that emit nothing. This module finds
    the best (Viterbi) path of the text through that matrix.

    It does the same job as torchaudio.functional.forced_align followed by merge_tokens, and reports spans
    and scores in the same form. To keep memory small it packs each back-pointer into 2 bits and keeps
    scores for two frames only, and it indexes with 64-bit integers. That lets a whole recording be aligned
    to its whole transcript in one go, without splitting the text.

Star tokens
    A star is a wildcard that may absorb any audio. Here it is an ordinary token whose emission column is 0
    at every frame, which is torchaudio's convention for MMS_FA (its multilingual forced-alignment model).
    The caller appends that column before calling.

Reads and writes
    No data files: arrays in, a Python list out. numba compiles `_viterbi` on first use and, because of
    `cache=True`, saves the compiled code in its on-disk cache for later runs.

How it is run
    It is imported, not run. ctc_align.py calls `forced_align_spans(log_probs, target_ids, 0)` in its
    "transcript" mode.
"""
import numba as nb
import numpy as np


@nb.njit(cache=True)
def _viterbi(lp, tokens, blank):
    """Best CTC path of `tokens` through the log-probability matrix `lp` (frames x classes).

    The path walks through the "extended" target: blank, token 0, blank, token 1, ..., blank, which has
    S = 2 * L + 1 states for L tokens. Returns the state occupied at every frame and the path's total score.
    """
    T = lp.shape[0]
    L = tokens.shape[0]
    S = 2 * L + 1
    NEG = -1e30

    # Extended target: even states are blanks, odd states are the tokens.
    ext = np.empty(S, np.int64)
    for s in range(S):
        ext[s] = blank if s % 2 == 0 else tokens[(s - 1) // 2]

    # Back-pointers: one 2-bit code per (frame, state), four states to a byte. The code is the number of
    # states the path moved forward to arrive here: 0 (stayed), 1 (next state) or 2 (skipped a blank).
    Wd = (S + 3) // 4
    bp = np.zeros((T, Wd), np.uint8)

    # Scores are kept for two frames only: the previous one and the current one.
    prev = np.full(S, NEG)
    cur = np.full(S, NEG)

    # Frame 0: a path starts in the leading blank or in the first token.
    prev[0] = lp[0, ext[0]]
    if S > 1:
        prev[1] = lp[0, ext[1]]

    for t in range(1, T):
        # States worth visiting at frame t: from `lo` upwards the end can still be reached in the frames
        # that are left, and `hi` is the furthest state reachable from the start.
        lo = S - 2 * (T - t)
        if lo < 0:
            lo = 0
        hi = 2 * t + 1
        if hi > S - 1:
            hi = S - 1

        for s in range(S):
            cur[s] = NEG

        for s in range(lo, hi + 1):
            # Best way into state s: stay, come from the state before, or come from two states before.
            # The last move skips a blank; it is allowed only into a token that differs from the previous one.
            best = prev[s]
            code = 0
            if s >= 1 and prev[s - 1] > best:
                best = prev[s - 1]
                code = 1
            if s >= 2 and ext[s] != blank and ext[s] != ext[s - 2] and prev[s - 2] > best:
                best = prev[s - 2]
                code = 2
            if best > NEG / 2:
                cur[s] = best + lp[t, ext[s]]
                bp[t, s >> 2] |= np.uint8(code << (2 * (s & 3)))

        tmp = prev
        prev = cur
        cur = tmp

    # A path may end in the final blank or in the last token; take the better of the two.
    s = S - 1
    if S > 1 and prev[S - 2] > prev[S - 1]:
        s = S - 2
    total = prev[s]

    # Follow the back-pointers from the last frame to the first.
    states = np.empty(T, np.int64)
    for t in range(T - 1, -1, -1):
        states[t] = s
        if t > 0:
            code = (bp[t, s >> 2] >> (2 * (s & 3))) & 3
            s -= code
    return states, total


def forced_align_spans(lp, tokens, blank=0):
    """Align `tokens` to `lp` and return one span per token.

    lp:     (T, C) float32 log-probabilities, with the star column already appended if stars are used.
    tokens: list of class indices (the target text).
    Returns [(start_frame, end_frame, mean_logprob), ...], one entry per token with the end frame exclusive,
    as torchaudio's merge_tokens reports them. Raises RuntimeError when the text cannot be aligned.
    """
    tokens = np.asarray(tokens, dtype=np.int64)
    L = len(tokens)

    # Feasibility: every token needs a frame of its own, and identical neighbours need a blank frame between.
    rep = int(np.sum(tokens[1:] == tokens[:-1])) if L > 1 else 0
    if lp.shape[0] < L + rep:
        raise RuntimeError("CTC infeasible")

    states, total = _viterbi(np.ascontiguousarray(lp, dtype=np.float32), tokens, blank)
    if total < -1e29:
        raise RuntimeError("no path")

    # Turn the per-frame states into per-token spans. Odd states are tokens; blank frames belong to no token.
    start = np.full(L, -1, np.int64)
    end = np.zeros(L, np.int64)
    ssum = np.zeros(L)
    T = lp.shape[0]
    for t in range(T):
        s = states[t]
        if s % 2 == 1:
            i = (s - 1) // 2
            if start[i] < 0:
                start[i] = t
            end[i] = t + 1
            ssum[i] += lp[t, tokens[i]]
    if (start < 0).any():
        raise RuntimeError("token without frames")

    # A token's score is the mean log-probability over its own frames.
    return [(int(a), int(b), float(c / (b - a))) for a, b, c in zip(start, end, ssum)]
