#!/usr/bin/env python
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Compute MMS_FA emissions for every recording, in short windows.

MMS_FA is torchaudio's forced-alignment model. For every 20 ms of audio it scores each of 28 tokens (blank,
a-z, apostrophe); this script stores those scores as log-probabilities. That table is the "emission" from
which ctc_align.py places words in time. The model is loaded without its optional "star" (wildcard) output;
ctc_align.py adds a star column itself where it needs one.

A recording is processed in windows of --win seconds (default 10), each with --ctx seconds of extra audio on
both sides (default 2). The frames that belong to the extra audio are cut away again, so that frame g of the
result corresponds to sample 320 * g of the recording. This is the scheme of our earlier forced-alignment
pass over these recordings, which found that the emissions collapse when the windows are long.

Reads:   --audio-dir, the recordings as rec*.wav. They must already be 16 kHz mono; nothing is resampled here.
Writes:  under --out, for each recording
           <rec>.npy    the emissions, float32, frames x 28
           <rec>.json   a summary: seconds, frame count, window settings, wall time, share of blank frames,
                        non-blank frames per second
         A recording whose two files already exist is skipped, so an interrupted run can be resumed.
Run:     python3 mms_emit.py --audio-dir audio16k --out emissions --win 10 --ctx 2 --device cuda
         --max-seconds N limits each recording to its first N seconds.
         In run_alignment.sh it runs after the windows are cut and before the alignment steps.

Prints one summary line per recording and a total.
"""
import argparse, glob, json, os, time
import numpy as np, soundfile as sf, torch
from torchaudio.pipelines import MMS_FA as bundle

# Samples per emission frame: 320 samples = 20 ms at 16 kHz, so 50 frames per second.
HOP = 320


def emissions(wav, model, win_s, ctx_s, dev):
    """Return the emissions of one recording as a (frames x tokens) array of log-probabilities.

    The recording is walked in windows of `win_s` seconds. Each window goes through the model together with
    `ctx_s` seconds of audio on both sides (as far as the recording reaches), and only the frames of the
    window itself are kept.
    """
    N = len(wav)
    win, ctx = int(win_s * 16000), int(ctx_s * 16000)
    out, s = [], 0
    while s < N:
        # The window is [s, e); with its context it is [a, b). All four are sample positions.
        e = min(s + win, N)
        a, b = max(0, s - ctx), min(N, e + ctx)
        x = torch.from_numpy(wav[a:b]).to(dev)[None]
        with torch.inference_mode():
            em, _ = model(x)
            em = torch.log_softmax(em[0].float(), dim=-1)

        # Keep the frames of [s, e) only: skip the frames of the left context and stop where the window ends.
        i0 = (s - a) // HOP
        i1 = min((e - a + HOP - 1) // HOP, em.shape[0])
        out.append(em[i0:i1].cpu())
        s = e
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--win", type=float, default=10.0)
    ap.add_argument("--ctx", type=float, default=2.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-seconds", type=float, default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # The MMS_FA acoustic model, without the star output.
    dev = torch.device(a.device)
    model = bundle.get_model(with_star=False).to(dev).eval()

    t_all = time.time()
    tot = 0.0
    for f in sorted(glob.glob(os.path.join(a.audio_dir, "rec*.wav"))):
        rec = os.path.basename(f)[:-4]
        outp = os.path.join(a.out, rec + ".npy")

        # Both output files exist already: this recording is done.
        if os.path.exists(outp) and os.path.exists(outp[:-4] + ".json"):
            continue

        wav, sr = sf.read(f, dtype="float32")
        if a.max_seconds:
            wav = wav[: int(a.max_seconds * sr)]
        t0 = time.time()
        em = emissions(wav, model, a.win, a.ctx, dev)
        np.save(outp, em.astype(np.float32))

        # Summary of this recording. Token 0 is the blank, so blank_frac is the share of frames whose best
        # token is the blank, and the last field counts the other frames per second of audio.
        meta = {"rec": rec, "seconds": len(wav) / 16000, "n_frames": int(em.shape[0]),
                "win_s": a.win, "ctx_s": a.ctx, "wall_s": round(time.time() - t0, 1),
                "blank_frac": float((em.argmax(-1) == 0).mean()),
                "nonblank_frames_per_s": float((em.argmax(-1) != 0).mean() * 50)}
        json.dump(meta, open(outp[:-4] + ".json", "w"))
        tot += meta["seconds"]
        print(f"{rec}: {meta['seconds']/60:.1f} min in {meta['wall_s']} s, blank_frac {meta['blank_frac']:.3f}, non-blank frames/s {meta['nonblank_frames_per_s']:.1f}", flush=True)
    print(f"emit done: {tot/3600:.2f} h in {time.time()-t_all:.0f} s", flush=True)


if __name__ == "__main__":
    main()
