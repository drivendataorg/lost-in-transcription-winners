#!/usr/bin/env python
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Recogniser pass of the Errington transcript repair: transcribe a list of audio segments with Whisper.

What it is for
    The repair pipeline compares the transcripts with what a speech recogniser hears in the same audio. This
    script produces the recogniser's side: one transcription per segment. The team decoded with one of its
    own fine-tuned Whisper-large-v3 checkpoints; any Whisper checkpoint directory can be passed as --model.
    Defaults: fp16 on a GPU (fp32 on the CPU), language=javanese, task=transcribe, beam search with 5 beams,
    batches of 16. Every segment is decoded on its own; nothing is carried over from one segment to the
    next.

Reads
    --segments FILE   JSON list of {"id", "rec", "start", "end"} (times in seconds), from make_segments.py
    --audio-dir DIR   the recordings as <rec>.wav at 16 kHz (the sample rate is checked)
    --model DIR       the Whisper checkpoint to decode with (model and processor files)

Writes
    --out FILE        JSONL, one line per segment with the keys
                      "id", "rec", "start", "end", "text", "score", "n_tok" and "cr".
                      score = beam-search score of the output (null if the decoder reports none),
                      n_tok = tokens in the output sequence other than padding (special tokens included),
                      cr = compression ratio of the text (UTF-8 bytes / zlib-compressed bytes).
                      Lines are appended and segments already in the file are skipped, so an interrupted
                      run can simply be started again.
    The console shows progress and totals only: segment counts, hours of audio, wall time and speed.

How it is run
    decode.py --segments segments_p1.json --audio-dir audio16k --model MODEL_DIR --out hyps_p1.jsonl
              [--beams 5] [--batch 16] [--max-new-tokens 440] [--device cuda] [--threads 2] [--limit N]

    run_alignment.sh calls it twice, both times with --batch 8 --max-new-tokens 300: on the pause-bounded
    windows (pass 1) and later on the candidate clips (pass 2).
"""
import argparse, json, os, time, zlib
import numpy as np, soundfile as sf, torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", required=True)
    ap.add_argument("--audio-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--beams", type=int, default=5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=440)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    # Work list: the segments that are not yet in the output file. With --limit only the first N of them
    # are kept. The list is then sorted longest first.
    segs = json.load(open(a.segments))
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            done.add(json.loads(l)["id"])
    segs = [s for s in segs if s["id"] not in done]
    if a.limit:
        segs = segs[: a.limit]
    segs.sort(key=lambda s: -(s["end"] - s["start"]))

    # Load the model: half precision on a GPU, full precision otherwise.
    dt = torch.float16 if a.device.startswith("cuda") else torch.float32
    proc = WhisperProcessor.from_pretrained(a.model)
    model = WhisperForConditionalGeneration.from_pretrained(a.model, torch_dtype=dt).to(a.device).eval()

    # Each recording is read once and kept in memory; segments are sliced out of it.
    audio = {}

    def get(rec):
        if rec not in audio:
            x, sr = sf.read(os.path.join(a.audio_dir, rec + ".wav"), dtype="float32")
            assert sr == 16000
            audio[rec] = x
        return audio[rec]

    t0 = time.time()
    n = 0
    secs = 0.0
    with open(a.out, "a") as fo:
        for i in range(0, len(segs), a.batch):
            # Cut the batch's segments out of their recordings and compute the Whisper input features.
            b = segs[i:i + a.batch]
            arrs = [get(s["rec"])[int(round(s["start"] * 16000)):int(round(s["end"] * 16000))] for s in b]
            feats = proc.feature_extractor(
                arrs, sampling_rate=16000, return_tensors="pt"
            ).input_features.to(a.device, dt)

            # Beam search, one independent decode per segment.
            with torch.inference_mode():
                out = model.generate(
                    feats,
                    language="javanese",
                    task="transcribe",
                    num_beams=a.beams,
                    max_new_tokens=a.max_new_tokens,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
            texts = proc.batch_decode(out.sequences, skip_special_tokens=True)
            sc = (
                out.sequences_scores.float().cpu().tolist()
                if getattr(out, "sequences_scores", None) is not None
                else [None] * len(b)
            )
            ntok = (out.sequences != proc.tokenizer.pad_token_id).sum(-1).cpu().tolist()

            # One JSON line per segment: the text, its beam score, token count and compression ratio.
            for s, t, q, k in zip(b, texts, sc, ntok):
                t = t.strip()
                bt = t.encode("utf-8")
                cr = len(bt) / max(1, len(zlib.compress(bt))) if bt else 0.0
                fo.write(json.dumps({"id": s["id"], "rec": s["rec"], "start": s["start"], "end": s["end"],
                                     "text": t, "score": q, "n_tok": int(k), "cr": round(cr, 3)},
                                    ensure_ascii=False) + "\n")
                secs += s["end"] - s["start"]
            fo.flush()
            n += len(b)

            # Progress every 20 batches ("x.. RT" is the decoding speed as a multiple of real time).
            if (i // a.batch) % 20 == 0:
                el = time.time() - t0
                print(
                    f"decoded {n}/{len(segs)} segments, {secs/3600:.2f} h audio, {el:.0f} s wall, "
                    f"x{secs/max(el,1e-9):.0f} RT",
                    flush=True,
                )

    el = time.time() - t0
    print(
        f"decode done: {n} segments, {secs/3600:.2f} h audio in {el:.0f} s (x{secs/max(el,1e-9):.0f} RT)",
        flush=True,
    )


if __name__ == "__main__":
    main()
