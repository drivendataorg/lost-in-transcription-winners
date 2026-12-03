# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Transcribe audio with a local Whisper checkpoint and save the transcripts as a manifest.

Such machine-made transcripts are called "pseudo-labels" in these scripts. This is step 3 of the
tier80c chain (scripts/build_injv_tier.sh); tier80c is the set of CC-BY (Creative Commons
Attribution) YouTube segments whose two pseudo-labels agree at 0.8 or more. In that chain the script
runs twice over the same segments, once per labelling model, and pl_arbitrate.py then compares the
two outputs. pipelines/focus/run_jpsbhv.sh also calls it as a plain batch decoder for its probe
manifests.

The model runs on this machine, so the audio and the transcripts stay local. It is loaded through
the WhisperEngine class of submission_src/asr_engine.py, the same class the inference code uses.
Decoding follows that engine's defaults (beam 5, batch 16, 30 s chunks, fp16 on a GPU; the engine's
LIT_* environment variables, such as LIT_NUM_BEAMS and LIT_BATCH_SIZE, change them), with the
language forced by --language. As a labeller the script is intended for open, external audio.

Reads   --manifest TSVs with a "clip" column (relative paths are resolved against the TSV's own
        directory) and/or --audio-dir trees (every wav, mp3, flac, m4a, ogg or webm file below them).
Writes  --out, a TSV with the columns clip and text, one row per clip.
Prints  progress counts and timing only.

Safe to re-run: clips already listed in --out are skipped and new rows are appended.

Usage:
  python scripts/pseudo_label_local.py --model <checkpoint dir> \
      --manifest <segments dir>/manifest.tsv --language javanese \
      --out <segments dir>/labels_s42.tsv
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

# The inference engine lives in submission_src/. Put that directory on the import path.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "submission_src"))

# File types picked up from --audio-dir trees.
AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".webm"}


def main() -> None:
    """Collect the clips, skip the ones already labelled, and transcribe the rest in chunks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--manifest", type=Path, nargs="*", default=[],
                        help="TSVs with a clip column (paths absolute or "
                             "resolved against the TSV's directory)")
    parser.add_argument("--audio-dir", type=Path, nargs="*", default=[])
    parser.add_argument("--language", default="javanese",
                        help="Whisper language to force (the FT models were "
                             "trained with a fixed token)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--chunk", type=int, default=64,
                        help="Clips per transcribe() call")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    # The engine class from submission_src/asr_engine.py (its directory was added to the path above).
    from asr_engine import WhisperEngine  # noqa: E402

    # Gather the clips to label: manifest rows first, then every audio file under the --audio-dir
    # trees. --limit keeps only the first N.
    paths: list[Path] = []
    for manifest in args.manifest:
        with open(manifest, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                clip = Path(row["clip"])
                if not clip.is_absolute():
                    clip = manifest.parent / clip
                paths.append(clip)
    for root in args.audio_dir:
        paths.extend(p for p in sorted(root.rglob("*"))
                     if p.suffix.lower() in AUDIO_SUFFIXES)
    if args.limit:
        paths = paths[: args.limit]

    # Resume: clips that already have a row in --out are skipped.
    done: set[str] = set()
    if args.out.exists():
        with open(args.out, newline="", encoding="utf-8") as f:
            done = {row["clip"] for row in csv.DictReader(f, delimiter="\t")}
    todo = [p for p in paths if str(p) not in done]
    print(f"{len(paths)} clips listed, {len(todo)} to label "
          f"({len(done)} already in {args.out})")

    # Load the model, then label --chunk clips at a time. Rows are appended and flushed after every
    # chunk, so the output on disk is complete up to the last finished chunk.
    engine = WhisperEngine(args.model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_header = not args.out.exists()
    labelled = failed = 0
    start = time.time()
    with open(args.out, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        if write_header:
            writer.writerow(["clip", "text"])
        for i in range(0, len(todo), args.chunk):
            batch = todo[i:i + args.chunk]
            try:
                texts = engine.transcribe(batch, args.language)
            except Exception as exc:  # noqa: BLE001 — label per clip instead
                # The whole chunk failed: retry its clips one by one. A clip that fails again is
                # written with an empty text and counted as failed.
                print(f"  batch at {i} failed ({type(exc).__name__}); "
                      f"retrying per clip")
                texts = []
                for p in batch:
                    try:
                        texts.append(engine.transcribe([p], args.language)[0])
                    except Exception as exc2:  # noqa: BLE001
                        print(f"    clip failed: {type(exc2).__name__}")
                        texts.append("")
                        failed += 1
            for p, text in zip(batch, texts):
                writer.writerow([str(p), text])
                labelled += 1
            f.flush()
            elapsed = time.time() - start
            print(f"  {min(i + args.chunk, len(todo))}/{len(todo)} "
                  f"({elapsed / max(labelled, 1):.2f}s/clip)", flush=True)

    print(f"Done: {labelled} labelled ({failed} failed) -> {args.out}")


if __name__ == "__main__":
    main()
