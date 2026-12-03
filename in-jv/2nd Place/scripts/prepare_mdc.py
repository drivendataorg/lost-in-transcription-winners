# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Prepare one MDC dialect-TTS corpus: 16 kHz mono WAV clips plus a clip<TAB>text manifest.

The Javanese dialect TTS corpora on MDC (Mozilla Data Collective) come as batch folders of WEBM
files with hashed names. Each batch has a `mapping.tsv` and/or a `mapping.xlsx` (columns:
audio_filename, sentence) that gives the sentence spoken in each file. This script pairs audio and
sentence by file name within each batch, converts the audio with ffmpeg and writes the manifest
that the trainer (training/finetune_whisper.py) reads. Run it once per corpus.

Reads:
  --root   the corpus folder; it is searched recursively for mapping.tsv, mapping.xlsx and *.webm

Writes:
  <out-dir>/clips/<batch folder>__<file name>.wav   16 kHz mono WAV
  <out-dir>/manifest.tsv                            columns: clip (absolute path), text

Run (ffmpeg must be on the PATH):
  python scripts/prepare_mdc.py --root /path/to/mdc/lumajang \
      --out-dir work/mdc_lumajang --workers 16

Diacritics (--fold aggressive | targeted | none):
  These corpora use much denser diacritics than the development-set references (Lumajang: é at
  about 253 per 1000 tokens, against about 3 per 1000 in the development set). The default,
  "aggressive", therefore strips every combining mark, é included, so that the targets follow the
  development-set convention. "targeted" applies the smaller map behind the trainer's
  --fold-diacritics option, which keeps é; "none" leaves the text as it is.

Good to know:
  * WAV files that already exist are not converted again.
  * Only aggregate counts are printed.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# text_norm.py lives in ../training, so that folder goes on the import path first.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "training"))

from text_norm import fold_diacritics  # noqa: E402


def read_tsv(path: Path) -> list[tuple[str, str]]:
    """Read (audio_filename, sentence) pairs from a mapping.tsv; rows missing either are skipped."""
    rows = []
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        for record in csv.DictReader(f, delimiter="\t"):
            name = (record.get("audio_filename") or "").strip()
            text = (record.get("sentence") or "").strip()
            if name and text:
                rows.append((name, text))
    return rows


def read_xlsx(path: Path) -> list[tuple[str, str]]:
    """Read (file name, sentence) pairs from the first two columns of a mapping.xlsx.

    Uses the workbook's active sheet and skips its first row (the header) and incomplete rows.
    """
    import openpyxl

    rows = []
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheet = book.active
    for index, values in enumerate(sheet.iter_rows(values_only=True)):
        if index == 0 or not values:
            continue
        name = str(values[0]).strip() if values[0] else ""
        text = str(values[1]).strip() if len(values) > 1 and values[1] else ""
        if name and text:
            rows.append((name, text))
    book.close()
    return rows


def convert(task: tuple[str, str]) -> bool:
    """Convert one (source, destination) pair to 16 kHz mono WAV with ffmpeg.

    Returns True if the destination already exists or ffmpeg exits without error. The worker pool
    in main() passes each task to it as one tuple.
    """
    src, dst = task
    if Path(dst).exists():
        return True
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
         "-i", src, "-ac", "1", "-ar", "16000", dst],
        capture_output=True)
    return result.returncode == 0


def main() -> None:
    """Pair transcripts with audio, convert the audio, then write the manifest and a summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fold", choices=["aggressive", "targeted", "none"],
                        default="aggressive")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    # Step 1: collect the transcripts. They are keyed by (batch folder, file name without
    # extension) rather than by name alone: Bojonegoro reuses the same hashed file name for
    # different recordings in different batches, so a name-only map would quietly pair audio with
    # the wrong sentence. The mapping.tsv files are read first, then the mapping.xlsx files; where
    # both list a file, the XLSX sentence is the one kept.
    transcripts: dict[tuple[Path, str], str] = {}
    duplicates = 0
    for path in sorted(args.root.rglob("mapping.tsv")):
        for name, text in read_tsv(path):
            key = (path.parent, Path(name).stem)
            if key in transcripts:
                duplicates += 1
            transcripts[key] = text
    xlsx_added = 0
    for path in sorted(args.root.rglob("mapping.xlsx")):
        for name, text in read_xlsx(path):
            key = (path.parent, Path(name).stem)
            if key not in transcripts:
                xlsx_added += 1
            transcripts[key] = text
    print(f"transcripts: {len(transcripts)} unique (dir,name) keys "
          f"({xlsx_added} contributed by xlsx, {duplicates} in-file duplicates)")

    # Step 2: index every WEBM file twice, by (folder, name) and by name alone. The second index
    # is only a fallback (see step 3); where a name occurs in several folders, it keeps the first
    # file found.
    audio_index: dict[tuple[Path, str], Path] = {}
    by_stem: dict[str, Path] = {}
    n_audio = 0
    for webm in args.root.rglob("*.webm"):
        n_audio += 1
        audio_index.setdefault((webm.parent, webm.stem), webm)
        by_stem.setdefault(webm.stem, webm)
    print(f"audio files indexed: {n_audio} "
          f"({len(audio_index)} unique (dir,name), {len(by_stem)} unique names)")

    # Step 3: pair each transcript with its audio file and plan the conversions.
    clips_dir = args.out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    tasks, rows, missing, cross_dir = [], [], 0, 0
    for (batch_dir, stem), text in transcripts.items():
        source = audio_index.get((batch_dir, stem))
        if source is None:
            # The transcript's batch folder holds no audio of that name: fall back to the
            # name-only index. These matches are counted and reported, because the same name
            # can belong to a different recording in another batch.
            source = by_stem.get(stem)
            if source is not None:
                cross_dir += 1
        if source is None:
            missing += 1
            continue

        # Fold the diacritics as asked (see the header), and skip rows left without text.
        if args.fold == "aggressive":
            text = fold_diacritics(text, aggressive=True)
        elif args.fold == "targeted":
            text = fold_diacritics(text)
        text = text.strip()
        if not text:
            continue

        # The output name carries the batch folder, because bare names repeat across batches.
        # The path is made absolute: the trainer resolves relative clip paths against
        # --clips-root (the Jember clips folder in the training recipes), where these would not
        # be found.
        destination = (clips_dir / f"{batch_dir.name}__{stem}.wav").resolve()
        tasks.append((str(source), str(destination)))
        rows.append((str(destination), text))
    print(f"matched {len(rows)} transcript/audio pairs "
          f"({missing} transcripts without audio, "
          f"{cross_dir} matched by name across batch dirs)")

    # Step 4: convert in parallel worker processes and count the failures.
    failures = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, ok in enumerate(pool.map(convert, tasks, chunksize=16), 1):
            if not ok:
                failures += 1
            if index % 2000 == 0:
                print(f"  ...converted {index}/{len(tasks)}", flush=True)

    # Step 5: write the manifest. Only the rows whose WAV file exists are kept.
    kept = [(clip, text) for clip, text in rows if Path(clip).exists()]
    manifest = args.out_dir / "manifest.tsv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["clip", "text"])
        writer.writerows(kept)

    # Step 6: add up the audio duration for the closing report. Files that cannot be read are
    # left out of the total.
    import soundfile as sf

    total = 0.0
    for clip, _ in kept:
        try:
            total += sf.info(clip).duration
        except Exception:  # noqa: BLE001
            pass
    print(f"Wrote {len(kept)} rows ({failures} conversion failures) to "
          f"{manifest}; {total / 3600:.2f} h audio; fold={args.fold}")


if __name__ == "__main__":
    main()
