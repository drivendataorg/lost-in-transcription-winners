"""Turn any folder of audio files into the competition's data layout, for inference on new data.

    python scripts/make_manifest.py --audio-dir /path/to/my_clips --data-dir work/data

Writes:
    work/data/clips/<file>            copies (or symlinks with --link) of every audio file
    work/data/test_metadata.csv       audio_filename,language   (language = "espnah")

That is the same layout the platform mounts at /code_execution/data. The `language` column
is only the track code on the platform too: the model infers the Nahuatl variety from its
own first-pass text, so no per-clip label is needed. Any format ffmpeg/libsndfile can read
works (mp3, wav, flac, ogg/opus, m4a); audio is resampled to 16 kHz mono internally.
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
from pathlib import Path

AUDIO_SUFFIXES = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".opus", ".aac"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--language", default="espnah",
                        help="value written to the language column (platform: espnah)")
    parser.add_argument("--link", action="store_true", help="symlink instead of copying")
    args = parser.parse_args()

    files = sorted(p for p in args.audio_dir.rglob("*")
                   if p.is_file() and p.suffix.lower() in AUDIO_SUFFIXES)
    if not files:
        raise SystemExit(f"no audio files under {args.audio_dir}")
    clips = args.data_dir / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    names: list[str] = []
    for src in files:
        name = src.name
        if name in names:  # flatten sub-folders without collisions
            name = "__".join(src.relative_to(args.audio_dir).parts)
        dst = clips / name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if args.link:
            os.symlink(src.resolve(), dst)
        else:
            shutil.copy2(src, dst)
        names.append(name)
    with (args.data_dir / "test_metadata.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["audio_filename", "language"])
        writer.writerows([n, args.language] for n in names)
    print(f"{len(names)} clips -> {clips}\nmanifest -> {args.data_dir / 'test_metadata.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
