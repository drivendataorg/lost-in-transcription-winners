#!/usr/bin/env python3
"""Cut Bangor Miami conversations into 16 kHz FLAC segments.

    python scripts/prep_miami_audio.py --segments data/processed/miami_segments.csv \
        --audio-dir data/raw/mdc/bangor_miami/miami/audios --out data/interim/miami16k [--workers 8]

Reads each MP3 once (lit_nah.audio.load_audio -> 16 kHz mono), writes <seg_id>.flac. Console: counts only.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))  # lit_nah


def cut(args) -> int:
    import soundfile as sf

    from lit_nah.audio import load_audio

    audio_dir, out, convo, segs = args
    src = Path(audio_dir) / f"{convo}.mp3"
    if not src.exists():
        return 0
    x = load_audio(src)
    n = 0
    for s in segs:
        dst = Path(out) / f"{s['seg_id']}.flac"
        if dst.exists():
            n += 1
            continue
        a, b = int(float(s["start_s"]) * 16000), int(float(s["end_s"]) * 16000)
        if b - a < 8000 or b > len(x) + 16000:
            continue
        sf.write(dst, x[a:b], 16000)
        n += 1
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--segments", default=str(ROOT / "data/processed/miami_segments.csv"))
    ap.add_argument("--audio-dir", default=str(ROOT / "data/raw/mdc/bangor_miami/miami/audios"))
    ap.add_argument("--out", default=str(ROOT / "data/interim/miami16k"))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    by = defaultdict(list)
    with open(a.segments, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            by[r["convo_id"]].append(r)
    jobs = [(a.audio_dir, a.out, c, s) for c, s in by.items()]
    with ProcessPoolExecutor(a.workers) as ex:
        n = sum(ex.map(cut, jobs))
    print(f"wrote/kept {n} segments from {len(by)} conversations -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
