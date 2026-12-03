#!/usr/bin/env python
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Cut each recording into consecutive windows of about 8-28 s that end at pauses.

The windows are what the recogniser (our fine-tuned Whisper-large-v3 model, run by decode.py) transcribes in
its first pass. tiering.py later takes its PSEUDO candidates, clips labelled by the recogniser, from the same
windows.

How a recording is cut:
  * Energy: 25 ms frames every 10 ms, in dB, smoothed over 100 ms.
  * Noise floor: the 10th percentile of that energy, per recording. A frame below floor + 6 dB is a pause.
  * From the current start s, look between s + 8 s and s + 28 s for the longest run of pause frames (at least
    0.15 s; the later run wins a tie) and cut at its centre. If there is none, cut at the quietest frame.

Reads:   --audio-dir, the recordings as rec*.wav (mono; 16 kHz in this pipeline).
Writes:  under --out, for each recording
           <rec>.windows.json   duration, noise floor, and every window with its start, end and speech
                                fraction (the share of its frames at least 10 dB above the floor)
           <rec>.energy.npy     the smoothed energy track, float16, one value per 10 ms
Run:     python3 windows.py --audio-dir audio16k --out windows
         CPU only. In run_alignment.sh it follows the transcript cleaning; make_segments.py reads its output.

Prints one summary line per recording and one for all windows together.
"""
import argparse, glob, json, os
import numpy as np, soundfile as sf

# Step between energy frames, in seconds.
HOP = 0.010


def energy_db(x, sr=16000):
    """Smoothed frame energy of `x` in dB: 25 ms frames every 10 ms, averaged over 10 frames (100 ms)."""
    win, hop = int(0.025 * sr), int(HOP * sr)
    n = 1 + max(0, (len(x) - win) // hop)
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    fr = x[idx].astype(np.float64)
    e = 10 * np.log10(np.mean(fr * fr, axis=1) + 1e-10)
    k = 10
    return np.convolve(e, np.ones(k) / k, mode="same")


def cut_windows(e, dur, floor, mn=8.0, mx=28.0, pause_db=6.0, min_pause=0.15):
    """Cut a recording of `dur` seconds into consecutive windows, given its energy track `e` and noise floor.

    Returns a list of [start, end] pairs in seconds. Every window is about `mn` to `mx` seconds long, except
    possibly the last one (see the end of the function).
    """
    # A frame is a pause when its energy is below the noise floor plus `pause_db`.
    pause = e < floor + pause_db
    wins, s = [], 0.0

    # Greedy cutting: while more than `mx` seconds remain, choose one cut between s + mn and s + mx.
    while dur - s > mx:
        a, b = int((s + mn) / HOP), int(min(dur, s + mx) / HOP)
        seg = pause[a:b]

        # Scan the runs of pause frames in that range. Keep the longest run of at least `min_pause` seconds
        # (a later run wins a tie) and note its centre frame.
        best, best_len, i = None, 0, 0
        while i < len(seg):
            if seg[i]:
                j = i
                while j < len(seg) and seg[j]:
                    j += 1
                L = j - i
                if L * HOP >= min_pause and L >= best_len:
                    best, best_len = (a + i + a + j) // 2, L
                i = j
            else:
                i += 1

        # No such pause: cut at the quietest frame of the range instead.
        if best is None:
            best = a + int(np.argmin(e[a:b]))
        c = best * HOP
        wins.append([round(s, 3), round(c, 3)])
        s = c

    # What is left at the end. A remainder under 3 s is added to the previous window if that window then
    # stays within 30 s; otherwise it becomes a window of its own. A remainder of 0.5 s or less is dropped.
    if dur - s > 0.5:
        if wins and dur - s < 3.0 and (dur - wins[-1][0]) <= 30.0:
            wins[-1][1] = round(dur, 3)
        else:
            wins.append([round(s, 3), round(dur, 3)])
    return wins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    allw = []
    for f in sorted(glob.glob(os.path.join(a.audio_dir, "rec*.wav"))):
        rec = os.path.basename(f)[:-4]
        x, sr = sf.read(f, dtype="float32")
        dur = len(x) / sr

        # Energy track, noise floor (10th percentile) and the windows.
        e = energy_db(x, sr)
        floor = float(np.percentile(e, 10))
        wins = cut_windows(e, dur, floor)

        # Speech fraction of each window: the share of its frames at least 10 dB above the floor.
        sp = e >= floor + 10.0
        wl = []
        for s, t in wins:
            fr = sp[int(s / HOP):int(t / HOP)]
            wl.append({"start": s, "end": t, "speech_frac": round(float(fr.mean()) if len(fr) else 0.0, 3)})

        np.save(os.path.join(a.out, rec + ".energy.npy"), e.astype(np.float16))
        json.dump({"rec": rec, "dur": dur, "floor_db": floor, "windows": wl},
                  open(os.path.join(a.out, rec + ".windows.json"), "w"))
        allw += [w["end"] - w["start"] for w in wl]
        print(f"{rec}: {len(wl)} windows, dur {dur/60:.1f} min, floor {floor:.1f} dB, speech-frac median {np.median([w['speech_frac'] for w in wl]):.2f}", flush=True)

    # Overall summary: the number of windows and percentiles of their length.
    allw = np.array(allw)
    print(f"TOTAL windows {len(allw)}; length s p0/10/50/90/100: "
          + "/".join(f"{np.percentile(allw, q):.1f}" for q in (0, 10, 50, 90, 100)))


if __name__ == "__main__":
    main()
