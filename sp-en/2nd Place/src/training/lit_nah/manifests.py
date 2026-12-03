"""Unified manifests for every audio corpus.

Every source is turned into a CSV with the columns in ``FIELDS``. Adapters exist
for the competition dev set (schema documented on the problem page), Tetelancingo
(schema documented on the problem page), Common Voice (standard schema) and a
generic auto-detecting TSV/CSV adapter for other MDC ASR datasets whose column
names were not documented publicly (Kaltepetlahtol ASR sets, etc.).

Only stdlib ``csv`` is used (pandas imports are blocked on some Windows hosts).
"""

from __future__ import annotations

import csv
import hashlib
from collections.abc import Iterable, Iterator
from pathlib import Path

from .textnorm import OrthographyOptions, convert_sentence, training_target

FIELDS = [
    "utt_id",
    "path",
    "text_raw",
    "text",
    "language",
    "speaker",
    "convo_id",
    "source",
    "split",
    "duration",
]

AUDIO_EXT = {".mp3", ".wav", ".flac", ".ogg", ".webm", ".m4a", ".opus"}

csv.field_size_limit(1 << 30)


def _sniff_reader(path: Path) -> csv.DictReader:
    f = open(path, encoding="utf-8-sig", newline="")
    header = f.readline()  # decide on the header: transcripts can contain more commas than tabs
    f.seek(0)
    delim = "\t" if header.count("\t") >= header.count(",") else ","
    return csv.DictReader(f, delimiter=delim, quoting=csv.QUOTE_NONE if delim == "\t" else csv.QUOTE_MINIMAL)


def write_manifest(rows: Iterable[dict], out: Path) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})
            n += 1
    return n


def read_manifest(path: Path | str) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["duration"] = float(r["duration"]) if r.get("duration") not in (None, "") else 0.0
    return rows


def _uid(source: str, key: str) -> str:
    return source + "_" + hashlib.sha1(key.encode()).hexdigest()[:16]


# ---------------------------------------------------------------- competition dev set


def competition_dev(root: Path, lowercase: bool = True) -> Iterator[dict]:
    """root = folder containing clips/ and metadata.tsv (nahuatl_dev/)."""
    meta = next((p for p in (root / "metadata.tsv", root / "metadata.csv") if p.exists()), None)
    if meta is None:
        raise FileNotFoundError(f"metadata.tsv not found under {root}")
    for r in _sniff_reader(meta):
        fn = r["audio_filename"]
        yield {
            "utt_id": Path(fn).stem,
            "path": str((root / "clips" / fn).resolve()),
            "text_raw": r.get("transcript", ""),
            "text": training_target(r.get("transcript", ""), lowercase=lowercase),
            "language": r.get("language", ""),
            "speaker": r.get("speaker", ""),
            "convo_id": r.get("convo_id", ""),
            "source": "comp_dev",
            "split": "dev",
            "duration": "",
        }


# ---------------------------------------------------------------- Tetelancingo (nhi)


def tetelancingo(root: Path, opt: OrthographyOptions, lowercase: bool = True, field: str = "sentence") -> Iterator[dict]:
    """Western Sierra Puebla Nahuatl corpus. Uses ``lid_tokens`` to convert only Nahuatl tokens.

    Tag convention per problem page: //nhi, //spa, //adapted-spanish-loan.
    """
    tables = [p for p in root.rglob("*") if p.suffix.lower() in {".tsv", ".csv"}]
    audio_index = {p.name: p for p in root.rglob("*") if p.suffix.lower() in AUDIO_EXT}
    for t in tables:
        rd = _sniff_reader(t)
        if not rd.fieldnames or "audio_file" not in rd.fieldnames:
            continue
        for r in rd:
            fn = Path(r["audio_file"]).name
            p = audio_index.get(fn)
            if p is None:
                continue
            raw = r.get(field) or r.get("sentence") or ""
            tags = None
            lid = r.get("lid_tokens") or ""
            if lid:
                # formats seen in docs: "word//nhi word//spa" or just "//nhi //spa"
                parts = lid.split()
                tags = [p.split("//")[-1] if "//" in p else p for p in parts]
                if len(tags) != len(raw.split()):
                    tags = None
            conv = convert_sentence(raw, tags, None, opt)
            yield {
                "utt_id": _uid("tetel", fn),
                "path": str(p.resolve()),
                "text_raw": raw,
                "text": training_target(conv, lowercase=lowercase),
                "language": "nhi",
                "speaker": r.get("speaker", ""),
                "convo_id": fn.split("_")[0] if "_" in fn else "",
                "source": "tetelancingo",
                "split": r.get("split", "train"),
                "duration": "",
            }


# ---------------------------------------------------------------- Common Voice


def common_voice(root: Path, language: str, opt: OrthographyOptions, lowercase: bool = True,
                 tables=("validated.tsv", "train.tsv", "dev.tsv", "test.tsv", "other.tsv")) -> Iterator[dict]:
    seen: set[str] = set()
    clips_dirs = [p for p in root.rglob("clips") if p.is_dir()]
    for name in tables:
        for t in root.rglob(name):
            for r in _sniff_reader(t):
                fn = r.get("path")
                if not fn or fn in seen:
                    continue
                if name == "other.tsv" and int(r.get("down_votes") or 0) > int(r.get("up_votes") or 0):
                    continue
                p = next((c / fn for c in clips_dirs if (c / fn).exists()), None)
                if p is None:
                    continue
                seen.add(fn)
                raw = r.get("sentence", "")
                yield {
                    "utt_id": _uid("cv" + language, fn),
                    "path": str(p.resolve()),
                    "text_raw": raw,
                    "text": training_target(convert_sentence(raw, None, None, opt, default_nahuatl=True), lowercase=lowercase),
                    "language": language,
                    "speaker": r.get("client_id", "")[:16],
                    "convo_id": "",
                    "source": f"cv_{language}",
                    "split": name.replace(".tsv", ""),
                    "duration": "",
                }


# ---------------------------------------------------------------- generic


AUDIO_COLS = ("audio_filename", "audio_file", "audio", "path", "file", "filename", "wav", "flac", "file_name", "audio_path")
TEXT_COLS = ("transcript", "transcription", "sentence", "text", "normalized_text", "orthographic", "trans")
SPK_COLS = ("speaker", "speaker_id", "client_id", "spk")


def generic_table(root: Path, source: str, language: str, opt: OrthographyOptions, lowercase: bool = True,
                  text_col: str | None = None, convert: bool = True) -> Iterator[dict]:
    """Auto-detect TSV/CSV tables with an audio column + text column under ``root``."""
    audio_index = {p.name: p for p in root.rglob("*") if p.suffix.lower() in AUDIO_EXT}
    for t in sorted(p for p in root.rglob("*") if p.suffix.lower() in {".tsv", ".csv"}):
        rd = _sniff_reader(t)
        cols = [c.strip() for c in (rd.fieldnames or [])]
        acol = next((c for c in AUDIO_COLS if c in cols), None)
        tcol = text_col if text_col in cols else next((c for c in TEXT_COLS if c in cols), None)
        if not acol or not tcol:
            continue
        scol = next((c for c in SPK_COLS if c in cols), None)
        split = t.stem
        for r in rd:
            fn = Path((r.get(acol) or "").replace("\\", "/")).name
            p = audio_index.get(fn)
            if p is None:
                continue
            raw = r.get(tcol) or ""
            conv = convert_sentence(raw, None, None, opt, default_nahuatl=True) if convert else raw
            yield {
                "utt_id": _uid(source, str(p)),
                "path": str(p.resolve()),
                "text_raw": raw,
                "text": training_target(conv, lowercase=lowercase),
                "language": r.get("language") or language,
                "speaker": (r.get(scol) or "") if scol else "",
                "convo_id": "",
                "source": source,
                "split": split,
                "duration": "",
            }


def fill_durations(rows: list[dict], workers: int = 8) -> list[dict]:
    from concurrent.futures import ThreadPoolExecutor

    from .audio import duration_seconds

    todo = [r for r in rows if not r.get("duration")]
    with ThreadPoolExecutor(workers) as ex:
        for r, d in zip(todo, ex.map(lambda r: duration_seconds(r["path"]), todo)):
            r["duration"] = round(d, 3)
    return rows
