"""Lost in Transcription (Spanish-Nahuatl) — submission entrypoint.

Runs in the official runtime container as `uv run src/main.py` with the working
directory at /code_execution:

    /code_execution/data/clips/...        (read-only test clips)
    /code_execution/data/test_metadata.csv
    /code_execution/src/main.py          (this file, unzipped from submission.zip)
    /code_execution/submission/          (we write submission.csv here)

Design rules, all of them aimed at "the smoke test must not fail":

1. The critical path (read manifest -> write submission.csv) uses the standard
   library only, so the run cannot die on a heavy/missing import.
2. submission.csv is written *before* any optional work (runtime probe), so a
   valid output file exists even if the optional part is slow or blows up.
3. Hard time budget. If we run out, the remaining clips get an empty transcript
   and the file is still written: a partial file scores, a missing file fails.
   Smoke tests must finish in under 1 minute, full runs in under 2 hours.
4. The manifest filename is resolved defensively (test_metadata.csv,
   submission_format.csv, metadata.tsv, then a directory listing) because the
   competition docs and the runtime repo name it differently.
5. Logs contain counts and timings only — never filenames, transcripts,
   durations or languages. Logging test-set information is a disqualification
   risk, and non-smoke logs are capped at 500 lines / 300 chars per line.
"""

from __future__ import annotations

import csv
import os
import sys
import time
from pathlib import Path

START = time.monotonic()

# --- configuration ---------------------------------------------------------

# The platform entrypoint sets this to "1" for smoke test runs.
IS_SMOKE = os.environ.get("LOST_IN_TRANSCRIPTION_IS_SMOKE", "0") == "1"

# All overridable so the same file can be run outside Docker during development.
ROOT = Path(os.environ.get("LIT_ROOT") or "/code_execution")
DATA_DIR = Path(os.environ.get("LIT_DATA_DIR") or ROOT / "data")
SUBMISSION_DIR = Path(os.environ.get("LIT_SUBMISSION_DIR") or ROOT / "submission")
CLIPS_DIR = DATA_DIR / "clips"
SUBMISSION_CSV = SUBMISSION_DIR / "submission.csv"

# Leave headroom under the hard platform limits (60 s smoke / 2 h full).
_DEFAULT_BUDGET = 40.0 if IS_SMOKE else 6600.0
TIME_BUDGET = float(os.environ.get("LIT_TIME_BUDGET_SECONDS") or _DEFAULT_BUDGET)

# Environment probe is useful while debugging a smoke test, noise otherwise.
PROBE_RUNTIME = (os.environ.get("LIT_PROBE_RUNTIME") or ("1" if IS_SMOKE else "0")) == "1"

MANIFEST_CANDIDATES = (
    ("test_metadata.csv", ","),  # documented platform manifest
    ("submission_format.csv", ","),  # runtime repo / local testing convention
    ("metadata.tsv", "\t"),  # dev set download, for local runs
)
AUDIO_SUFFIXES = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".opus", ".aac"}
COLUMNS = ["audio_filename", "transcript"]


def log(message: str) -> None:
    """One short line per event. Truncated to stay inside the 300-char log cap."""
    print(f"[{time.monotonic() - START:7.2f}s] {message}"[:290], flush=True)


def remaining() -> float:
    return TIME_BUDGET - (time.monotonic() - START)


# --- manifest --------------------------------------------------------------


def _read_delimited(path: Path, delimiter: str) -> list[dict[str, str]]:
    """Read a csv/tsv manifest into [{audio_filename, language}, ...]."""
    rows: list[dict[str, str]] = []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle, delimiter=delimiter):
            filename = (row.get("audio_filename") or "").strip()
            if filename:
                rows.append(
                    {
                        "audio_filename": filename,
                        "language": (row.get("language") or "").strip(),
                    }
                )
    return rows


def load_manifest() -> list[dict[str, str]]:
    """Ordered, de-duplicated list of clips to predict.

    Uses the first manifest found, then appends any filename that only appears
    in another manifest. Every ground-truth row needs a prediction — a missing
    row is a hard scoring error, an extra row is harmless.
    """
    found: list[tuple[str, list[dict[str, str]]]] = []
    for name, delimiter in MANIFEST_CANDIDATES:
        path = DATA_DIR / name
        if not path.is_file():
            continue
        try:
            rows = _read_delimited(path, delimiter)
        except Exception as exc:  # noqa: BLE001 - never fail on a bad manifest
            log(f"WARNING could not parse {name}: {type(exc).__name__}")
            continue
        if rows:
            found.append((name, rows))

    manifest: list[dict[str, str]] = []
    seen: set[str] = set()
    for name, rows in found:
        added = 0
        for row in rows:
            if row["audio_filename"] not in seen:
                seen.add(row["audio_filename"])
                manifest.append(row)
                added += 1
        log(f"manifest {name}: {len(rows)} rows, {added} new")

    if manifest:
        return manifest

    # Last resort: list the clips directory.
    if CLIPS_DIR.is_dir():
        clips = sorted(
            p.name for p in CLIPS_DIR.iterdir() if p.suffix.lower() in AUDIO_SUFFIXES
        )
        log(f"WARNING no manifest file found; listed {len(clips)} clips instead")
        return [{"audio_filename": name, "language": ""} for name in clips]

    log(f"ERROR no manifest and no clips directory under {DATA_DIR}")
    return []


# --- transcription ---------------------------------------------------------


def load_transcriber():
    """Load the ASR backend, falling back to empty predictions on any failure."""

    class _Empty:
        name = "empty"

        def transcribe(self, audio_path: Path, language: str = "") -> str:  # noqa: ARG002
            return ""

    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from asr import load_transcriber as _load  # noqa: PLC0415

        transcriber = _load()
        log(f"backend: {getattr(transcriber, 'name', type(transcriber).__name__)}")
        return transcriber
    except Exception as exc:  # noqa: BLE001
        log(f"WARNING backend load failed ({type(exc).__name__}); using empty transcripts")
        return _Empty()


def normalize(text: object) -> str:
    """Plain single-line text. The scorer normalizes punctuation itself."""
    if text is None:
        return ""
    return " ".join(str(text).split())


# Keeps the backend alive until the process ends: freeing kenlm models can abort the
# process from C++ (seen in the Modal e2e test: msync ErrnoException -> SIGABRT) before
# submission.csv is written. main() exits via os._exit after flushing, skipping native
# destructors entirely.
_KEEPALIVE: list = []


def predict(manifest: list[dict[str, str]]) -> list[dict[str, str]]:
    transcriber = load_transcriber()
    _KEEPALIVE.append(transcriber)
    rows: list[dict[str, str]] = []
    failures = 0
    skipped = 0

    for index, item in enumerate(manifest):
        if remaining() <= 0:
            skipped = len(manifest) - index
            rows.extend(
                {"audio_filename": row["audio_filename"], "transcript": ""}
                for row in manifest[index:]
            )
            break
        try:
            text = transcriber.transcribe(
                CLIPS_DIR / item["audio_filename"], language=item.get("language", "")
            )
        except Exception:  # noqa: BLE001 - one bad clip must not lose the run
            failures += 1
            text = ""
        rows.append(
            {"audio_filename": item["audio_filename"], "transcript": normalize(text)}
        )

    if failures:
        log(f"WARNING {failures} clip(s) raised during transcription -> empty transcript")
    if skipped:
        log(f"WARNING time budget hit; {skipped} clip(s) left empty")
    diagnose_predictions(rows)
    return rows


# --- self-diagnostics ------------------------------------------------------
# WER is impossible here: the test set ships no transcripts. What we CAN report is
# aggregate statistics of OUR OWN OUTPUT plus runtime facts. Deliberately coarse and
# corpus-level only - never per-clip text, filenames, or durations, since logging
# information about the test dataset is a disqualification risk.


def diagnose_predictions(rows: list[dict[str, str]]) -> None:
    """Health check on our own predictions.

    DISQUALIFICATION SAFETY: the rules forbid logging information about the test
    dataset. Anything derived from prediction *content* (length, character rates) is
    indirectly derived from test audio, so it is gated to SMOKE RUNS ONLY - smoke data
    is a small sample of training-like/fake data, not the held-out test set.

    On real submissions we log only the empty-prediction count, which is a statement
    about whether OUR code worked, not about the data.
    """
    texts = [row["transcript"] for row in rows]
    total = len(texts)
    if not total:
        return

    empty = sum(1 for t in texts if not t.strip())
    # failure signal about our own pipeline - safe on any run
    log(f"pred health: {total} rows, {empty} empty ({100.0 * empty / total:.1f}%)")
    if empty > total * 0.1:
        log(f"WARNING {100.0 * empty / total:.0f}% of predictions are EMPTY")

    if not IS_SMOKE:
        return  # nothing content-derived on the real test set

    words = [len(t.split()) for t in texts]
    chars = "".join(texts).lower()
    n_chars = max(1, len(chars))
    log(f"[smoke] mean {sum(words) / total:.1f} words/clip")

    # Orthography self-check: did the model emit the competition convention (k/s/u/j,
    # ts) or drift back to Spanish spelling (qu/c, h, tz)? Baseline Whisper scored
    # k=4.3 vs the reference's k=57.1, so this single line detects a silent regression.
    probes = {"k": "k", "qu": "qu", "j": "j", "ts": "ts", "tz": "tz", "z": "z"}
    rates = {name: 1000.0 * chars.count(pat) / n_chars for name, pat in probes.items()}
    log("[smoke] ortho/1k chars: " + " ".join(f"{k}={v:.1f}" for k, v in rates.items())
        + "  (target k~57 qu~5 j~25 ts~5 tz~0)")
    if rates["k"] < 20:
        log("[smoke] WARNING low 'k' rate -> model may be emitting Spanish orthography")


def probe_environment() -> None:
    """Log runtime facts (not test data) - notably whether the image pre-ships models.

    A `huggingface_models/` directory appeared in /code_execution between the Sept 11
    and Sept 18 runs; if it holds usable weights we may not need to bundle our own.
    """
    for label, path in (("cwd", ROOT), ("hf_models", ROOT / "huggingface_models")):
        try:
            if not path.is_dir():
                log(f"env {label}: MISSING")
                continue
            entries = sorted(p.name for p in path.iterdir())
            log(f"env {label}: {len(entries)} entries -> {entries[:12]}")
            if label == "hf_models":
                for child in list(path.iterdir())[:6]:
                    if child.is_dir():
                        inner = sorted(p.name for p in child.iterdir())[:8]
                        log(f"  hf/{child.name}: {inner}")
        except Exception as exc:  # noqa: BLE001 - diagnostics must never fail the run
            log(f"env {label}: error {type(exc).__name__}")


# --- output ----------------------------------------------------------------


# Never write an empty transcript: the platform validator reportedly rejects a submission
# with even one empty cell. Against a non-empty reference, one word scores the same as an
# empty prediction (N deletions -> N-1 deletions + 1 substitution), or better if it happens
# to match. "uan" = the most frequent word in dev-train references.
FALLBACK_TRANSCRIPT = "uan"


def write_submission(rows: list[dict[str, str]]) -> None:
    """Write submission/submission.csv with correct CSV quoting."""
    filled = 0
    for row in rows:
        if not row["transcript"].strip():
            row["transcript"] = FALLBACK_TRANSCRIPT
            filled += 1
    if filled:
        log(f"[fallback] {filled} empty transcript(s) replaced with a placeholder word")
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    with SUBMISSION_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, quoting=csv.QUOTE_MINIMAL)
        writer.writeheader()
        writer.writerows(rows)


def verify_submission(expected: int) -> bool:
    """Re-read what we just wrote and check shape (not content)."""
    try:
        with SUBMISSION_CSV.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            count = sum(1 for _ in reader)
    except Exception as exc:  # noqa: BLE001
        log(f"ERROR could not re-read submission.csv: {type(exc).__name__}")
        return False

    if header != COLUMNS:
        log(f"ERROR header is {header}, expected {COLUMNS}")
        return False
    if count != expected:
        log(f"ERROR wrote {count} rows, expected {expected}")
        return False
    log(f"submission.csv OK: {count} rows, {SUBMISSION_CSV.stat().st_size} bytes")
    return True


# --- optional environment probe (smoke runs only, after the CSV exists) -----


def probe_runtime() -> None:
    from importlib.metadata import PackageNotFoundError, version  # noqa: PLC0415

    log(f"python {sys.version.split()[0]}")

    packages = [
        "torch",
        "transformers",
        "faster-whisper",
        "ctranslate2",
        "librosa",
        "soundfile",
        "pandas",
        "polars",
    ]
    installed = []
    for name in packages:
        try:
            installed.append(f"{name}=={version(name)}")
        except PackageNotFoundError:
            installed.append(f"{name}=MISSING")
    log("packages: " + ", ".join(installed))

    # Decoding one clip proves ffmpeg/audio I/O works. No clip details logged.
    sample = next(
        (p for p in sorted(CLIPS_DIR.iterdir()) if p.suffix.lower() in AUDIO_SUFFIXES),
        None,
    ) if CLIPS_DIR.is_dir() else None
    if sample is not None and remaining() > 15:
        errors = []
        for reader in ("librosa", "soundfile"):
            try:
                if reader == "librosa":
                    import librosa  # noqa: PLC0415

                    audio, sample_rate = librosa.load(str(sample), sr=16000, mono=True)
                    frames = audio.shape[0]
                else:
                    import soundfile  # noqa: PLC0415

                    audio, sample_rate = soundfile.read(str(sample))
                    frames = audio.shape[0]
                log(f"audio decode OK via {reader} ({sample_rate} Hz, {frames} frames)")
                break
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{reader}: {type(exc).__name__}")
        else:
            log("WARNING audio decode failed -> " + ", ".join(errors))

    if remaining() > 20:
        try:
            import torch  # noqa: PLC0415

            if torch.cuda.is_available():
                log(f"cuda OK: {torch.cuda.device_count()} device(s), {torch.cuda.get_device_name(0)}")
            else:
                log("cuda NOT available (torch.cuda.is_available() is False)")
        except Exception as exc:  # noqa: BLE001
            log(f"WARNING torch probe failed: {type(exc).__name__}")
    else:
        log("skipping cuda probe (time budget)")


# --- entrypoint ------------------------------------------------------------


def main() -> int:
    log(f"start (smoke={IS_SMOKE}, budget={TIME_BUDGET:.0f}s)")
    log(f"data={DATA_DIR} exists={DATA_DIR.is_dir()} clips_dir_exists={CLIPS_DIR.is_dir()}")

    manifest = load_manifest()
    if not manifest:
        return 1
    log(f"predicting {len(manifest)} clip(s)")
    if IS_SMOKE:
        # SMOKE ONLY (dev-derived clips): S05/S06 never matched azz/nhi/nhw from `language`,
        # so record the raw values + what asr.variety_of maps them to. Never on real runs.
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from asr import variety_of  # noqa: PLC0415

            for name, _ in MANIFEST_CANDIDATES:
                if (DATA_DIR / name).is_file():
                    with (DATA_DIR / name).open(encoding="utf-8-sig") as handle:
                        log(f"[smoke] {name} header: {handle.readline().strip()[:200]}")
            values = sorted({repr(m.get("language", "")) for m in manifest})
            log(f"[smoke] language values: {values[:8]}")
            log("[smoke] mapped: " + str(sorted({variety_of(m.get("language", "")) or "-"
                                                 for m in manifest})))
        except Exception as exc:  # noqa: BLE001
            log(f"[smoke] language probe failed: {type(exc).__name__}")

    rows = predict(manifest)
    write_submission(rows)
    ok = verify_submission(len(manifest))

    # runtime facts only; cheap and safe, so run it on full submissions too
    try:
        probe_environment()
    except Exception as exc:  # noqa: BLE001
        log(f"WARNING env probe failed: {type(exc).__name__}")

    if PROBE_RUNTIME:
        try:
            probe_runtime()
        except Exception as exc:  # noqa: BLE001 - probe must never fail the run
            log(f"WARNING probe failed: {type(exc).__name__}")

    log(f"done in {time.monotonic() - START:.2f}s (ok={ok})")
    return 0 if ok else 1


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
