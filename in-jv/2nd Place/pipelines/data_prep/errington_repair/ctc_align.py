#!/usr/bin/env python
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Forced alignment for the Errington transcript repair: puts times on transcript words and recogniser words.

What it is for
    The script finds where words are spoken, by CTC (connectionist temporal classification) forced
    alignment against the emissions of MMS_FA, torchaudio's multilingual forced-alignment model.
    mms_emit.py has already written those emissions: one row of character log-probabilities per 20 ms
    frame. There are two modes.

    transcript  "Aligner (a)" of the pipeline, the acoustic route (anchor.py is aligner (b), the route through
                the recogniser's text). The whole cleaned transcript of a recording is aligned to the
                whole recording in one go, using the memory-lean aligner in ctc_viterbi.py. A <star> token,
                a wildcard that may absorb any audio (log-probability 0 at every frame, torchaudio's own
                convention for MMS_FA), is placed at the start, at the end, at every stretch the transcript
                marks as unintelligible and at every token with no alignable letters (digits). With
                --star-turns a star also sits wherever a new speaker turn begins, so speech between turns
                that was not transcribed is absorbed there instead of being smeared over neighbouring words.
                Each word gets a score: the mean log-probability over its emitting (non-blank) frames.

    hyps        Times for the recogniser's words. Each window's hypothesis (a line of decode.py's output) is
                aligned to the frames of its own window with torchaudio.functional.forced_align, with a
                star at both ends. anchor.py and tiering.py read these times.

Reads
    transcript  --pairs FILE     one alignment per line: rec <TAB> text_rec <TAB> kind. Recording `rec` is
                                 aligned with the transcript of `text_rec`; `kind` is a label copied to the
                                 output. run_alignment.sh writes "true" pairs (a recording with its own
                                 transcript) and "null" pairs (a recording with another recording's
                                 transcript). The null pairs form the "rotation null": their scores show
                                 what a wrong transcript can reach, and make_clips.py turns them into
                                 null score percentiles.
                --text-dir DIR   <text_rec>.transcript.json, from clean_transcripts.py
                --emis-dir DIR   <rec>.npy, from mms_emit.py
    hyps        --hyps FILE      recogniser output (JSONL), from decode.py
                --emis-dir DIR   as above

Writes
    transcript  <out>/<rec>__<text_rec>__S.json with --star-turns, <out>/<rec>__<text_rec>__U.json without:
                per-word rows [token index, start s, end s, score, frames], the time ranges the stars
                absorbed, and a short summary (counts, wall time, mean and median word score).
    hyps        <out>/<rec>.hypwords.json: per window, rows [word index, subword, start s, end s, score].
    The console shows aggregates only (counts, timings, score mean and median).

How it is run
    ctc_align.py transcript --pairs pairs_all.tsv --text-dir text --emis-dir emissions --out align
                            [--star-turns] [--shard K/N]
    ctc_align.py hyps --hyps hyps_p1.jsonl --emis-dir emissions --out hypwords [--device cuda]

    In "transcript" mode, --shard K/N takes every N-th pair starting with pair K (counting from 0), so
    several processes can share one list, and a pair whose output file already exists is skipped.
    --device chooses where "hyps" mode runs (the CPU is the fallback); "transcript" mode accepts the option
    but always aligns on the CPU. run_alignment.sh shows both calls in pipeline order.
"""
import argparse, json, os, sys, time
import numpy as np, torch
import torchaudio.functional as F
from torchaudio.pipelines import MMS_FA as bundle

# common.py and ctc_viterbi.py sit next to this script; make them importable from any working directory.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import align_form, official_normalize
from ctc_viterbi import forced_align_spans

# The MMS_FA character dictionary without a star: 28 classes, with the CTC blank "-" at index 0.
DIC = bundle.get_dict(star=None)
assert DIC["-"] == 0 and len(DIC) == 28
# The star is added by hand as one more emission column, at index 28.
STAR = 28
# Seconds per emission frame.
FRAME = 0.02


def run_align(em_np, seq, device):
    """Align one target sequence with torchaudio; used for the short recogniser windows of "hyps" mode.

    em_np: (T, 28) emission log-probabilities; seq: target class indices, which may include STAR.
    Runs on `device` first and falls back to the CPU if that fails.
    Returns ([(start_frame, end_frame, score), ...] with one entry per target, the device that worked).
    A score is the mean log-probability over the target's frames. Raises if there are too few frames for
    the targets, or if the alignment fails on every device.
    """
    T, L = em_np.shape[0], len(seq)

    # CTC needs one frame per target, plus a blank frame between two identical neighbours.
    rep = sum(1 for i in range(1, L) if seq[i] == seq[i - 1])
    if T < L + rep:
        raise RuntimeError(f"CTC infeasible T={T} L+rep={L + rep}")

    last = None
    for dev in ([device, "cpu"] if device != "cpu" else ["cpu"]):
        try:
            em = torch.from_numpy(em_np)
            # The star column is all zeros: log-probability 0 at every frame.
            if STAR in seq:
                em = torch.cat([em, torch.zeros(T, 1)], dim=1)
            em = em.to(dev)
            tg = torch.tensor(seq, dtype=torch.int32, device=dev)
            labels, scores = F.forced_align(em[None], tg[None], blank=0)
            spans = F.merge_tokens(labels[0].cpu(), scores[0].cpu(), blank=0)
            del em, tg, labels, scores
            if dev != "cpu":
                torch.cuda.empty_cache()
            if len(spans) != L:
                raise RuntimeError(f"merge_tokens {len(spans)} != {L}")
            return [(s.start, s.end, float(s.score)) for s in spans], dev
        except Exception as e:  # noqa
            # Keep the error, free GPU memory and try the next device.
            last = e
            if dev != "cpu":
                torch.cuda.empty_cache()
    raise last


def transcript_seq(tokens, star_turns):
    """Build the alignment target for a whole transcript.

    tokens: cleaned transcript tokens from clean_transcripts.py. A word token carries "a", its list of
    alignable subwords (letters a-z and apostrophe), and "t", its speaker-turn index. {"unk": 1} marks a
    stretch the transcript itself calls unintelligible.
    Returns (seq, owner): seq holds one class index per character, plus the STAR wildcards;
    owner[i] is the index of the token that seq[i] belongs to, or -1 for a star.
    """
    # A star opens the sequence.
    seq, owner = [STAR], [-1]
    prev_t = None
    for k, tok in enumerate(tokens):
        # Unintelligible stretches and tokens with no alignable letters become a star (never two in a row).
        if tok.get("unk") or not tok.get("a"):
            if seq[-1] != STAR:
                seq.append(STAR)
                owner.append(-1)
            prev_t = tok.get("t", prev_t)
            continue

        # With --star-turns, the start of a new speaker turn gets a star as well.
        if star_turns and prev_t is not None and tok["t"] != prev_t and seq[-1] != STAR:
            seq.append(STAR)
            owner.append(-1)
        prev_t = tok["t"]

        # The word itself: one target per character.
        for sub in tok["a"]:
            for c in sub:
                seq.append(DIC[c])
                owner.append(k)

    # A star closes the sequence.
    if seq[-1] != STAR:
        seq.append(STAR)
        owner.append(-1)
    return seq, owner


def words_from_spans(spans, owner, n_tokens):
    """Collapse per-character spans into per-word rows.

    Returns (words, stars).
    words: [token index, start s, end s, score, frames] for every aligned token, in transcript order. The
           score is the mean log-probability over the frames of the word's characters.
    stars: [start s, end s] of every star, i.e. the audio each star absorbed.
    """
    acc = {}
    stars = []
    for (s, e, sc), o in zip(spans, owner):
        if o < 0:
            stars.append([round(s * FRAME, 3), round(e * FRAME, 3)])
            continue
        # Per token: start frame, end frame (exclusive), frame-weighted score sum, frame count.
        d = acc.setdefault(o, [s, e, 0.0, 0])
        d[0] = min(d[0], s)
        d[1] = max(d[1], e)
        d[2] += sc * (e - s)
        d[3] += (e - s)

    words = []
    for k in range(n_tokens):
        if k in acc:
            s, e, ssum, nfr = acc[k]
            words.append(
                [k, round(s * FRAME, 3), round(e * FRAME, 3), round(ssum / max(nfr, 1), 4), int(nfr)]
            )
    return words, stars


def cmd_transcript(a):
    """Mode "transcript": align whole transcripts to whole recordings and write one JSON file per pair."""
    # Each line of the pairs file: a recording, the recording whose transcript is aligned to it, and a label.
    pairs = [l.rstrip("\n").split("\t") for l in open(a.pairs) if l.strip()]

    # --shard K/N keeps every N-th pair starting with pair K.
    sk, sn = map(int, a.shard.split("/"))
    pairs = [p for i, p in enumerate(pairs) if i % sn == sk]

    os.makedirs(a.out, exist_ok=True)
    for rec, trec, kind in pairs:
        # The file name ends in S (stars at speaker turns) or U (without). Finished pairs are skipped.
        outp = os.path.join(a.out, f"{rec}__{trec}__{'S' if a.star_turns else 'U'}.json")
        if os.path.exists(outp):
            continue

        tokens = json.load(open(os.path.join(a.text_dir, trec + ".transcript.json")))["tokens"]
        em = np.load(os.path.join(a.emis_dir, rec + ".npy"))
        seq, owner = transcript_seq(tokens, a.star_turns)

        # Append the all-zero star column and align on the CPU with the memory-lean aligner (ctc_viterbi.py).
        # A pair that cannot be aligned is reported by the name of the error and skipped.
        t0 = time.time()
        try:
            lp = np.concatenate([em, np.zeros((em.shape[0], 1), np.float32)], axis=1) if STAR in seq else em
            spans, dev = forced_align_spans(lp, seq, 0), "cpu-numba"
        except Exception as e:  # noqa
            print(f"{rec}<-{trec} [{kind}] FAILED {type(e).__name__}", flush=True)
            continue

        # Per-word times and scores, plus a short summary, go into the pair's JSON file.
        words, stars = words_from_spans(spans, owner, len(tokens))
        sc = np.array([w[3] for w in words]) if words else np.array([0.0])
        meta = {
            "rec": rec,
            "text_rec": trec,
            "kind": kind,
            "star_turns": a.star_turns,
            "n_frames": int(em.shape[0]),
            "n_targets": len(seq),
            "n_stars": int(sum(1 for o in owner if o < 0)),
            "device": dev,
            "wall_s": round(time.time() - t0, 1),
            "word_score_mean": float(sc.mean()),
            "word_score_median": float(np.median(sc)),
            "words": words,
            "stars": stars,
        }
        json.dump(meta, open(outp, "w"))
        print(
            f"{rec}<-{trec} [{kind}{'/S' if a.star_turns else '/U'}] targets={len(seq)} T={em.shape[0]} "
            f"dev={dev} {meta['wall_s']}s word-score mean {meta['word_score_mean']:.3f} "
            f"median {meta['word_score_median']:.3f}",
            flush=True,
        )


def cmd_hyps(a):
    """Mode "hyps": put times on the recogniser's words.

    Each window's hypothesis (one line of decode.py's JSONL) is aligned to the emission frames of that
    window only, with a star at both ends. Writes <out>/<rec>.hypwords.json, one file per recording.
    """
    os.makedirs(a.out, exist_ok=True)

    # Load the hypotheses and group them by recording.
    hyps = {}
    for l in open(a.hyps):
        h = json.loads(l)
        hyps[h["id"]] = h
    by_rec = {}
    for hid, h in hyps.items():
        by_rec.setdefault(h["rec"], []).append(h)

    n_ok = n_fail = n_empty = 0
    for rec in sorted(by_rec):
        outp = os.path.join(a.out, rec + ".hypwords.json")
        em_all = np.load(os.path.join(a.emis_dir, rec + ".npy"))
        res = []
        for h in sorted(by_rec[rec], key=lambda x: x["start"]):
            # Normalise the text with the competition scorer's normaliser (common.py), then split every
            # word into its alignable subwords. A window with nothing to align gets an empty word list.
            words = official_normalize(h["text"] or "").split()
            subs = []   # (word_idx, subword)
            for wi, w in enumerate(words):
                for sw in align_form(w):
                    subs.append((wi, sw))
            if not subs:
                n_empty += 1
                res.append({"id": h["id"], "start": h["start"], "end": h["end"], "words": []})
                continue

            # The window's own frames, cut out of the recording's emissions.
            f0, f1 = int(round(h["start"] / FRAME)), min(em_all.shape[0], int(round(h["end"] / FRAME)))
            em = em_all[f0:f1]

            # Target: star, the characters of every subword, star. owner = index into subs, -1 for a star.
            seq, owner = [STAR], [-1]
            for si, (wi, sw) in enumerate(subs):
                for c in sw:
                    seq.append(DIC[c])
                    owner.append(si)
            seq.append(STAR)
            owner.append(-1)

            # A window that cannot be aligned is recorded with "fail": 1 and no words.
            try:
                spans, _ = run_align(em, seq, a.device)
            except Exception:  # noqa
                n_fail += 1
                res.append({"id": h["id"], "start": h["start"], "end": h["end"], "words": [], "fail": 1})
                continue

            # Collapse the character spans into one span and one frame-weighted mean score per subword.
            acc = {}
            for (s, e, sc), o in zip(spans, owner):
                if o < 0:
                    continue
                d = acc.setdefault(o, [s, e, 0.0, 0])
                d[0] = min(d[0], s)
                d[1] = max(d[1], e)
                d[2] += sc * (e - s)
                d[3] += e - s

            # Output rows: [word index, subword, start s, end s, score], with times on the recording's clock.
            out = []
            for si, (wi, sw) in enumerate(subs):
                s, e, ssum, nfr = acc[si]
                out.append([
                    wi,
                    sw,
                    round(h["start"] + s * FRAME, 3),
                    round(h["start"] + e * FRAME, 3),
                    round(ssum / max(nfr, 1), 3),
                ])
            n_ok += 1
            res.append({"id": h["id"], "start": h["start"], "end": h["end"], "words": out})
        json.dump({"rec": rec, "windows": res}, open(outp, "w"))
    print(f"hyp alignment: windows aligned {n_ok}, empty {n_empty}, failed {n_fail}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    # "transcript" mode
    t = sub.add_parser("transcript")
    t.add_argument("--pairs", required=True)
    t.add_argument("--text-dir", required=True)
    t.add_argument("--emis-dir", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--star-turns", action="store_true")
    t.add_argument("--device", default="cuda")
    t.add_argument("--shard", default="0/1")

    # "hyps" mode
    h = sub.add_parser("hyps")
    h.add_argument("--hyps", required=True)
    h.add_argument("--emis-dir", required=True)
    h.add_argument("--out", required=True)
    h.add_argument("--device", default="cuda")

    a = ap.parse_args()
    cmd_transcript(a) if a.cmd == "transcript" else cmd_hyps(a)


if __name__ == "__main__":
    main()
