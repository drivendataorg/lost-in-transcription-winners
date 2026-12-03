#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Forced alignment on CPU, and cutting long recordings at their pauses. A library: it prints nothing.

What it is for
  Given a recording and its transcript, find when each word is spoken, then split the recording at its
  longest pauses into clips of at most 30 s. Each clip comes back with its start and end time, its share of
  the transcript and an alignment score. prepare_lumajang_asr.py (one folder up) uses it for recordings
  longer than 30 s.

The recipe
  Model    torchaudio's MMS_FA forced-alignment model, built without the optional "star" token.
  Text     each word is romanised with uroman and reduced to the model's alphabet.
  Cutting  a dynamic programme picks the fewest clips of at most 30 s (at least 3 s where possible), cuts at
           the largest gaps between words and keeps up to 0.5 s of margin.
  Score    a clip's score is the mean, over its words, of each word's mean frame log-probability.

Reads and writes
  No files. Callers pass a waveform (1-D float tensor, 16 kHz) and a transcript string and get plain Python
  records back. torchaudio downloads and caches the MMS_FA weights on first use.

How it is used (imported, not run)
  from fa_cut import Aligner
  A = Aligner(threads=8)
  words, idx, toks = A.prep(transcript)
  em, rec = A.row(wav, words, idx, toks)    # rec["clips"] holds one dict per clip; see Aligner.row
"""
import re, unicodedata
import numpy as np

# The model works on 16 kHz audio; every conversion between samples and seconds below uses this rate.
SR = 16000


class Aligner:
    """Aligns a transcript to a recording and proposes where to cut the recording.

    The usual order is prep() on the transcript, then row() on the audio. row() runs the whole chain
    (emissions -> align -> cut_row) and returns one record for the recording.
    """

    def __init__(self, threads=8, single_pass_max_sec=150.0, chunk_sec=60.0, overlap_sec=8.0,
                 max_clip_sec=30.0, min_clip_sec=3.0, margin_sec=0.5):
        """Load the alignment model and the romaniser, and store the settings.

        threads              CPU threads torch may use
        single_pass_max_sec  recordings up to this length go through the model in one piece
        chunk_sec            window length used for longer recordings
        overlap_sec          overlap between consecutive windows
        max_clip_sec         longest clip the cutter may produce
        min_clip_sec         shortest clip the cutter aims for (waived when no such set of cuts exists)
        margin_sec           most of a pause that a clip may keep on either side of a cut
        """
        import torch, torchaudio
        import uroman as ur
        torch.set_num_threads(threads)
        self.torch = torch
        import torchaudio.functional as F
        self.F = F

        # MMS_FA is torchaudio's forced-alignment bundle. Its dictionary maps each character the model knows
        # to an output index; "-" is the blank, so ALPHA is the set of real characters.
        b = torchaudio.pipelines.MMS_FA
        self.model = b.get_model(with_star=False).eval()
        self.DICT = b.get_dict(star=None)
        self.ALPHA = {c for c in self.DICT if c != "-"}
        self.urom = ur.Uroman()

        self.sp, self.cs, self.ov = single_pass_max_sec, chunk_sec, overlap_sec
        self.maxc, self.minc, self.margin = max_clip_sec, min_clip_sec, margin_sec

    def romanize(self, w):
        """Romanise one word and keep only the characters the model knows. May return an empty string.

        The word is romanised with uroman, lower-cased and decomposed (NFKD), so that accents separate from
        their letters and fall away in the filter.
        """
        r = self.urom.romanize_string(w).lower()
        r = unicodedata.normalize("NFKD", r)
        return "".join(c for c in r if c in self.ALPHA)

    def prep(self, raw):
        """Turn a transcript into what the aligner needs.

        Returns (words, idx, toks):
          words  every whitespace-separated token of the transcript, markup included
          idx    the positions in `words` of the tokens that will be aligned
          toks   for each of those tokens, the model's ids for its romanised characters

        A token counts as markup when it contains <, >, [ or ]. A token is aligned when it is not markup and
        still has characters after romanisation.
        """
        t = unicodedata.normalize("NFC", raw or "")

        # Put spaces around markup such as <...> or [...], so that tags come apart from the words they touch.
        words = re.sub(r"(<[^<>]{0,30}>|\[[^\[\]]{0,40}\])", r" \1 ", t).split()
        idx, toks = [], []
        for i, w in enumerate(words):
            if "<" in w or ">" in w or "[" in w or "]" in w:
                continue  # markup tokens are never aligned
            r = self.romanize(w)
            if r:
                idx.append(i)
                toks.append([self.DICT[c] for c in r])
        return words, idx, toks

    def emissions(self, wav):
        """Run the model on a waveform and return its frame-wise log-probabilities, shape (frames, classes).

        Recordings up to single_pass_max_sec go through in one piece. Longer ones are processed in
        overlapping windows, and half of each overlap is trimmed from both neighbours, so that every stretch
        of audio is covered about once.
        """
        torch = self.torch
        n = wav.numel()
        with torch.inference_mode():
            if n <= self.sp * SR:
                em, _ = self.model(wav[None])
                return em[0]

            # Window, overlap and hop in samples. One emission frame is counted per 320 samples (20 ms), so
            # `trim` is half the overlap, in frames.
            W = int(self.cs * SR)
            O = int(self.ov * SR)
            hop = W - O
            trim = int(round((O / 2) / 320))
            pieces = []
            start = 0
            while True:
                end = min(start + W, n)
                em, _ = self.model(wav[start:end][None])
                em = em[0]
                # The first window keeps its leading edge and the last window its trailing edge; every
                # other edge is trimmed.
                lo = 0 if start == 0 else trim
                hi = em.shape[0] if end == n else em.shape[0] - trim
                pieces.append(em[lo:hi])
                if end == n:
                    break
                start += hop
            return torch.cat(pieces)

    def align(self, em, toks):
        """Force-align the token sequence to the emissions.

        Returns one (start_frame, end_frame, score) triple per word, where the score is the mean
        log-probability of the word's frames. Returns None when the text cannot be aligned: no tokens, too
        few frames, or a span count that does not match the token count.
        """
        torch, F = self.torch, self.F
        flat = [t for w in toks for t in w]
        L = len(flat)
        T = em.shape[0]
        if L == 0:
            return None

        # An alignment needs at least one frame per token, plus one more wherever the same token comes twice
        # in a row (a blank has to separate them).
        need = L + sum(1 for i in range(1, L) if flat[i] == flat[i - 1])
        if need > T:
            return None

        # forced_align labels every frame; merge_tokens turns those labels into one span per token.
        labels, scores = F.forced_align(em[None], torch.tensor([flat], dtype=torch.int32), blank=0)
        labels, scores = labels[0], scores[0]
        spans = F.merge_tokens(labels, scores.exp(), blank=0)
        if len(spans) != L:
            return None

        # Group the token spans back into words. A word runs from the start of its first token to the end of
        # its last one, and its score is the mean frame log-probability over that stretch.
        out = []
        k = 0
        for w in toks:
            s = spans[k].start
            e = spans[k + len(w) - 1].end
            k += len(w)
            out.append((s, e, float(scores[s:e].mean())))
        return out

    def cut_row(self, wt, dur):
        """Choose where to cut a recording, given the (start, end) time in seconds of each aligned word.

        Returns the clips as (start_sec, end_sec, first_word, end_word), end_word exclusive. A recording that
        already fits in max_clip_sec comes back as a single clip. Returns None when no set of cuts keeps
        every clip within max_clip_sec.
        """
        N = len(wt)
        if dur <= self.maxc:
            return [(0.0, dur, 0, N)]

        # Boundary k is the pause between word k-1 and word k; boundary 0 is the start of the recording and
        # boundary N its end. For each boundary we note where a clip ending there stops (ends), where a clip
        # starting there begins (starts) and how long the pause is (gap). A clip keeps up to `margin` seconds
        # of a pause but never more than half of it, so neighbouring clips do not overlap.
        starts = [0.0] + [0.0] * N
        ends = [0.0] * N + [dur]
        gap = [0.0] * (N + 1)
        for k in range(1, N):
            e_prev, s_k = wt[k - 1][1], wt[k][0]
            mid = (e_prev + s_k) / 2
            ends[k] = min(e_prev + self.margin, mid)
            starts[k] = max(s_k - self.margin, mid)
            gap[k] = s_k - e_prev

        # Dynamic programme over the boundaries. best[j] is the best way to cover the words before boundary
        # j, stored as (number of clips, minus the total pause at the cuts). Tuples compare left to right, so
        # fewer clips win first and longer pauses at the cut points break ties. The first pass asks every
        # clip to last at least min_clip_sec; if no such cut exists, the second pass drops that minimum.
        for min_sec in (self.minc, 0.0):
            INF = (10 ** 9, 0.0)
            best = [INF] * (N + 1)
            back = [-1] * (N + 1)
            best[0] = (0, 0.0)
            for j in range(1, N + 1):
                # Try each earlier boundary i as the start of the clip that ends at j. Going further back
                # only makes the clip longer, so stop at the first one over the limit.
                i = j - 1
                while i >= 0:
                    d = ends[j] - starts[i]
                    if d > self.maxc:
                        break
                    if best[i][0] < 10 ** 9 and d >= min_sec:
                        cand = (best[i][0] + 1, best[i][1] - gap[i])
                        if cand < best[j]:
                            best[j] = cand
                            back[j] = i
                    i -= 1

            # If the end of the recording was reached, follow the back-pointers to list the clips in order.
            if best[N][0] < 10 ** 9:
                cuts = []
                j = N
                while j > 0:
                    cuts.append((starts[back[j]], ends[j], back[j], j))
                    j = back[j]
                return cuts[::-1]
        return None

    def row(self, wav, words, idx, toks, keep_text=True, em=None):
        """Align one recording to one transcript and cut it into clips.

        `words, idx, toks` come from prep(). Pass `em` to reuse emissions already computed for this audio,
        for example to align a second transcript against it.

        Returns (em, record). The record always holds dur (seconds), n_words (tokens in the transcript) and
        n_align (how many of them are aligned), and then:
          feasible    whether the text could be aligned; when it is False, nothing more is set
          row_lp      the mean word score over the whole recording
          uncuttable  set to True only when no valid set of cuts exists; there are no clips in that case
          clips       one dict per clip: s and e (start and end, seconds), n_words (aligned words in the
                      clip), lp (the clip score: the mean of its word scores) and, if keep_text, text
        """
        if em is None:
            em = self.emissions(wav)
        T = em.shape[0]
        dur = wav.numel() / SR
        ratio = wav.numel() / T / SR  # seconds per emission frame
        rec = {"dur": round(dur, 3), "n_words": len(words), "n_align": len(idx)}

        al = self.align(em, toks)
        if al is None:
            rec["feasible"] = False
            return em, rec

        # Word times in seconds, and the score of each word.
        wt = [(s * ratio, e * ratio) for s, e, _ in al]
        lp = [z[2] for z in al]
        rec["feasible"] = True
        rec["row_lp"] = float(np.mean(lp))

        cuts = self.cut_row(wt, dur)
        if cuts is None:
            rec["uncuttable"] = True
            return em, rec

        clips = []
        for (cs, ce, wi, wj) in cuts:
            # wi and wj count aligned words; o0 and o1 are the matching positions in the full word list.
            # Tokens that were not aligned stay with the aligned word before them, and the first clip also
            # takes anything that comes before the first aligned word.
            o0 = 0 if wi == 0 else idx[wi]
            o1 = len(words) if wj == len(idx) else idx[wj]
            c = {
                "s": round(cs, 3),
                "e": round(ce, 3),
                "n_words": wj - wi,
                "lp": float(np.mean(lp[wi:wj])) if wj > wi else float("nan")
            }
            if keep_text:
                c["text"] = " ".join(words[o0:o1])
            clips.append(c)
        rec["clips"] = clips
        return em, rec
