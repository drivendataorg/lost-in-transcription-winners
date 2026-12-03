"""Competition entrypoint: transcribe every clip listed in the manifest and
write submission/submission.csv. Runs inside the no-network container.

This Source Code Form is subject to the terms of the Mozilla Public
License, v. 2.0. If a copy of the MPL was not distributed with this file,
You can obtain one at https://mozilla.org/MPL/2.0/.
"""

from __future__ import annotations

import csv
import os
import sys
import time
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from asr_engine import load_engine, transcribe_manifest  # noqa: E402

# Tier 2-I decode guards (v20 Part 1c). SHIP_GUARDS is flipped to True only
# by the packaging step, and only if the packet measured a same-sign gain on
# BOTH eval_short and pooled-clean. The runtime sets no environment
# variables, so the shipped defaults must live here. The cap (4.0 words/s)
# sits above every instrument's p99 speech rate (injv_speech_rate.csv).
SHIP_GUARDS = False
if SHIP_GUARDS:
    os.environ.setdefault("LIT_NO_REPEAT_NGRAM", "3")
    os.environ.setdefault("LIT_COMPRESSION_RATIO_THRESHOLD", "2.4")
    os.environ.setdefault("LIT_MAX_WORDS_PER_SEC", "4.0")

DATA_DIR = Path(os.environ.get("LIT_DATA_DIR", "/code_execution/data"))
SUBMISSION_PATH = Path(
    os.environ.get("LIT_SUBMISSION_PATH", "/code_execution/submission/submission.csv")
)


def log(message: str) -> None:
    # Log budget is 500 lines; keep output sparse and content-free.
    print(message, flush=True)


def resolve_model() -> str:
    """Bundled weights take priority; a HF hub id only works with network
    (i.e., local development), so it is the fallback."""
    override = os.environ.get("LIT_MODEL")
    if override:
        return override
    bundled = SRC_DIR / "model"
    if bundled.is_dir():
        return str(bundled)
    return "openai/whisper-large-v3"


def read_manifest() -> list[dict]:
    """Rows with audio_filename (+ language when test_metadata.csv exists),
    in submission_format order."""
    fmt_path = DATA_DIR / "submission_format.csv"
    meta_path = DATA_DIR / "test_metadata.csv"
    source = fmt_path if fmt_path.exists() else meta_path
    with open(source, newline="", encoding="utf-8") as f:
        rows = [{"audio_filename": r["audio_filename"]} for r in csv.DictReader(f)]

    languages: dict[str, str] = {}
    if meta_path.exists():
        with open(meta_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if "language" in r:
                    languages[r["audio_filename"]] = r["language"]
    for row in rows:
        row["language"] = languages.get(row["audio_filename"])
    return rows


def main() -> None:
    start = time.time()
    rows = read_manifest()
    log(f"Loaded manifest: {len(rows)} clips")

    model = resolve_model()
    log(f"Loading model: {model}")
    engine = load_engine(model, log=log)

    clips = [
        (row["audio_filename"], DATA_DIR / "clips" / row["audio_filename"], row["language"])
        for row in rows
    ]
    results = transcribe_manifest(engine, clips, log=log)

    # Optional duration-scaled length cap (Tier 2-I). OFF unless
    # LIT_MAX_WORDS_PER_SEC is set; it is measured before it ships (v20 1c).
    # Duration comes from test_metadata.csv, else from the audio header
    # (D63-3: belt and braces, never skip the guard for a missing column).
    wps = os.environ.get("LIT_MAX_WORDS_PER_SEC", "").strip()
    wps = float(wps) if wps else None
    durations: dict = {}
    if wps:
        meta_path = DATA_DIR / "test_metadata.csv"
        if meta_path.exists():
            try:
                with open(meta_path, newline="", encoding="utf-8") as f:
                    for m in csv.DictReader(f):
                        try:
                            durations[m["audio_filename"]] = float(m.get("file_duration_seconds") or "")
                        except (TypeError, ValueError):
                            pass
            except Exception:  # noqa: BLE001
                pass
        missing = [r["audio_filename"] for r in rows if r["audio_filename"] not in durations]
        if missing:
            try:
                import soundfile as sf
                for fn in missing:
                    try:
                        durations[fn] = sf.info(str(DATA_DIR / "clips" / fn)).duration
                    except Exception:  # noqa: BLE001
                        pass
            except Exception:  # noqa: BLE001
                pass
        log(f"LENGTH GUARD {wps} words/s: durations for {len(durations)}/{len(rows)} clips "
            f"({len(rows) - len(missing)} from metadata, {len([m for m in missing if m in durations])} from audio headers)")
    capped = 0
    SUBMISSION_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(SUBMISSION_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["audio_filename", "transcript"])
        for row in rows:
            text = results.get(row["audio_filename"], "")
            if wps and row["audio_filename"] in durations:
                limit = max(1, int(wps * durations[row["audio_filename"]]))
                words = text.split()
                if len(words) > limit:
                    text = " ".join(words[:limit]); capped += 1
            writer.writerow([row["audio_filename"], text])
    if wps:
        log(f"LENGTH GUARD capped {capped}/{len(rows)} transcripts")

    log(f"Wrote {len(rows)} predictions in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
