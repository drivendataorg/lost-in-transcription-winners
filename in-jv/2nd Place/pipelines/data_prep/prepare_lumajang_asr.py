#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Prepare the Lumajang-ASR corpus for training: recordings + transcripts -> 16 kHz FLAC clips + a manifest.

The corpus is the Mozilla Data Collective (MDC) dataset "ASR Javanese-Lumajang Dialect"
(cmumq51mj0aacny078eindv36). It is one of the two corpora added in the short "breadth insert" epoch
(stage 1b); pipelines/arm_E/build_stage_manifests.py takes the manifest written here as its --lumajang input.

This script runs every step on one machine. READY_lumajang_asr.json (next to this file) is the record of
our run: counts, hours, the threshold and the manifest checksum.

Reads
  --tsv        the dataset TSV (columns audio_filename, speaker_number, proposed transcription,
               post-edited transcription); only the first and the last are used
  --audio-dir  the folder holding the recordings named in audio_filename

Writes, under --out
  clips/<recording>_cNN.flac  one 16 kHz mono 16-bit FLAC per kept clip
  manifest_norm.tsv           a "clip<TAB>text" header, then one row per kept clip (absolute clip paths)
  prepare_aggregate.json      counts, hours, the score threshold and why clips were dropped. The same JSON
                              is printed, and the script prints nothing else.

Steps
  1. Read the TSV. A recording's target text is its post-edited transcription, whitespace collapsed.
  2. Decode every recording with librosa.load(sr=16000, mono=True) and convert it to 16-bit PCM.
     (The run record lists the decoders as librosa for 1,314 recordings and ffmpeg for 6; this script uses
     librosa for all of them.)
  3. Recordings of 30 s or less stay whole, one clip each. Longer ones are force-aligned on CPU with
     torchaudio's MMS_FA model (tools/fa_cut.py) and cut at their largest inter-word pauses into clips of at
     most 30 s, with up to 0.5 s of margin. A long recording that cannot be aligned or cut is dropped.
  4. To set a quality bar, each long recording is also aligned against a wrong transcript: the previous long
     recording's. The scores of these "null" clips show what a mismatch looks like, and a cut clip is kept
     only if it scores above their --pct percentile (the 95th by default; -0.874 in our run).
  5. Every clip must then pass the filters: non-empty text, at most 800 characters, non-empty after the
     scorer's text normaliser (normalize_text in training/text_norm.py) and the default diacritic fold,
     at most 440 Whisper tokens, 1-30 s long, 0.3-4.5 words per second.
  6. The text written to the manifest is fold_diacritics(text, aggressive=True), which strips every
     combining mark, as scripts/prepare_mdc.py does for the TTS corpora. (The run record lists one more
     text step, "typographic quotes/dashes/ellipsis mapped to ASCII after the fold"; this script does not
     apply it.)

Our run, as its record shows: 1,320 source recordings (585 of them long, so aligned) -> 1,849 clips /
9.89 h (735 whole + 1,114 cut).

Usage
  prepare_lumajang_asr.py --tsv DATASET.tsv --audio-dir AUDIO_DIR --out OUT_DIR [--threads 8] [--pct 95]

It needs the packages in requirements-min.txt. The Whisper tokenizer files and the MMS_FA weights are
downloaded and cached by their libraries on first use.
"""
import argparse, collections, csv, json, os, sys
from pathlib import Path
import numpy as np

# Make the two local modules importable: the aligner in tools/ (beside this file) and the text normaliser
# in training/ (two levels above this folder).
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "tools"))
sys.path.insert(0, str(HERE.parents[1] / "training"))

# All audio is handled at 16 kHz.
SR = 16000


def main():
    """Run the whole preparation: read, decode, align and cut, filter, then write clips and manifest."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", required=True)
    ap.add_argument("--audio-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--pct", type=float, default=95.0)
    a = ap.parse_args()

    # The heavy libraries are imported here, once the arguments have been parsed.
    import librosa, soundfile as sf, torch
    from fa_cut import Aligner
    from text_norm import normalize_text, fold_diacritics
    from transformers import WhisperTokenizer

    # Whisper tokenizer with the Javanese transcription prefix, used only to count tokens in the filters.
    tok = WhisperTokenizer.from_pretrained("openai/whisper-large-v3")
    tok.set_prefix_tokens(language="javanese", task="transcribe")

    out = Path(a.out)
    (out / "clips").mkdir(parents=True, exist_ok=True)
    src = list(csv.DictReader(open(a.tsv, encoding="utf-8"), delimiter="\t"))
    A = Aligner(threads=a.threads)

    # Steps 1-2. Decode every recording to 16 kHz mono 16-bit PCM (all of it is held in memory), set its
    # target text, and note which recordings are longer than 30 s.
    pcm, longs = {}, []
    for k, r in enumerate(src):
        p = os.path.join(a.audio_dir, r["audio_filename"])
        try:
            y, _ = librosa.load(p, sr=SR, mono=True)
        except Exception:
            # Added in verification: libsndfile rejects 6 recordings of the corpus ("file is malformed");
            # decode those with ffmpeg, as the run record's decoder counts show our run did.
            import subprocess
            y = np.frombuffer(subprocess.run(
                ["ffmpeg", "-v", "error", "-i", p, "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                capture_output=True, check=True).stdout, dtype=np.float32)
        pcm[k] = np.clip(np.round(np.asarray(y, dtype=np.float32) * 32768.0), -32768, 32767).astype(np.int16)
        r["_text"] = " ".join((r.get("post-edited transcription") or "").split())
        if len(pcm[k]) / SR > 30.0:
            longs.append(k)

    # Steps 3-4. Align every long recording twice: against its own transcript (the result we keep) and
    # against the transcript of the previous long recording (a deliberate mismatch; the first recording
    # pairs with the last). The second alignment reuses the emissions of the first, so the model runs once
    # per recording.
    prepped = {k: A.prep(src[k]["_text"]) for k in longs}
    true, null = {}, []
    for j, k in enumerate(longs):
        wav = torch.from_numpy(pcm[k].astype(np.float32) / 32768.0)
        em, rec = A.row(wav, *prepped[k], keep_text=True)
        true[k] = rec
        kn = longs[(j - 1) % len(longs)]
        if kn != k:
            _, nrec = A.row(wav, *prepped[kn], keep_text=False, em=em)
            null.append(nrec)

    # The bar for cut clips is the --pct percentile of the mismatched ("null") clip scores. With no null
    # scores at all, the bar is -inf and every cut clip clears it.
    n_lp = np.array([c["lp"] for r in null for c in r.get("clips", []) if not np.isnan(c["lp"])])
    thr = float(np.percentile(n_lp, a.pct)) if len(n_lp) else float("-inf")

    # Step 5. List the candidate clips of each recording and filter them. `drop` counts rejections by
    # reason; `rows` collects (clip path, manifest text, duration, cut from a long recording?) for the
    # clips we keep.
    drop = collections.Counter()
    rows = []
    for k, r in enumerate(src):
        if k in true:
            # Long recording: dropped as a whole if it could not be aligned or cut. Otherwise one candidate
            # per cut, each flagged with whether it clears the bar.
            rec = true[k]
            if not rec.get("feasible"):
                drop["alignment_infeasible"] += 1
                continue
            if rec.get("uncuttable"):
                drop["uncuttable"] += 1
                continue
            cands = [(c["s"], c["e"], c["text"], c["lp"] > thr) for c in rec["clips"]]
        else:
            # Short recording: the whole file is the only candidate.
            cands = [(0.0, len(pcm[k]) / SR, r["_text"], True)]

        for ci, (s, e, text, ok) in enumerate(cands):
            if not ok:
                drop["below_null_threshold"] += 1
                continue
            text = " ".join(text.split())
            s0 = int(round(s * SR))
            s1 = min(int(round(e * SR)), len(pcm[k]))
            dur = (s1 - s0) / SR

            # Text filters. `norm` is the text after the scorer's normaliser and the targeted diacritic
            # fold; the token limit applies to whichever of the two forms is longer.
            if not text:
                drop["empty_text"] += 1
                continue
            if len(text) > 800:
                drop["over_800_chars"] += 1
                continue
            norm = fold_diacritics(normalize_text(text).strip())
            if not norm:
                drop["empty_after_normalizer"] += 1
                continue
            if max(len(tok(text).input_ids), len(tok(norm).input_ids)) > 440:
                drop["over_440_tokens"] += 1
                continue

            # Length and speaking-rate (words per second) filters.
            if not (1.0 <= dur <= 30.0):
                drop["duration_outside_1_30s"] += 1
                continue
            if not (0.3 <= len(text.split()) / dur <= 4.5):
                drop["rate_outside_0.3_4.5_wps"] += 1
                continue

            # Step 6. The clip is kept: write its audio and remember its manifest row. The clip number is
            # the candidate's position within its recording; the stored text is the aggressively folded form.
            path = out / "clips" / f"{Path(r['audio_filename']).stem}_c{ci:02d}.flac"
            sf.write(str(path), pcm[k][s0:s1], SR, format="FLAC", subtype="PCM_16")
            rows.append((str(path.resolve()), fold_diacritics(text, aggressive=True), dur, k in true))

    # Write the manifest: a header line, then the clip path and text of every kept clip.
    with open(out / "manifest_norm.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["clip", "text"])
        w.writerows((c, t) for c, t, _, _ in rows)

    # Save and print the aggregate counts. They hold numbers only, no transcript text.
    agg = {
        "source_rows": len(src),
        "long_rows": len(longs),
        "null_threshold": round(thr, 3),
        "rows": len(rows),
        "rows_whole_clip": sum(1 for x in rows if not x[3]),
        "rows_cut_from_long_clips": sum(1 for x in rows if x[3]),
        "hours": round(sum(x[2] for x in rows) / 3600, 4),
        "dropped": dict(drop)
    }
    json.dump(agg, open(out / "prepare_aggregate.json", "w"), indent=1)
    print(json.dumps(agg))


if __name__ == "__main__":
    main()
