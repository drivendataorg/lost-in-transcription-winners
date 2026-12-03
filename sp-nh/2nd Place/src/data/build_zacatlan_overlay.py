"""Local script: apply the corpus owner's revised Zacatlán-Tepetzintla transcripts (edition 2026-08-14) to the MDC ASR clips as a text overlay.

Source: competition code, originally `src/data/build_zacatlan_overlay.py`; logic unchanged (comments scrubbed, paths adapted to this archive).

Apply the corpus owner's corrected Zacatlán-Tepetzintla transcripts (ed-2026-08-14, shared
with challenge participants) to Pugh's MDC ASR dataset (built from the ed-2026-02-05 transcripts).

The clips stay the same; only the text changes. For each ASR row we look up the segment
in the updated .trs of the same recording with the SAME start/end time (Pugh cut clips at
Sync boundaries) and, for two-speaker turns, pick the speaker whose text is closest to the
February text. A replacement is accepted only if it is still recognisably the same utterance
(similarity >= MIN_SIM), so a boundary shift can never pair a clip with another sentence.

Output: data/zacatlan_asr/transcription_overlay_2026-08-14.tsv  (id, transcription, sim)
        -> upload to the volume next to train.tsv; pipeline_lib.load_amith_cv_rows applies it.

Run locally:  python src/data/build_zacatlan_overlay.py
"""

from __future__ import annotations

import csv
import difflib
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # archive root
sys.path.insert(0, str(Path(__file__).resolve().parent))
import trs_lib  # noqa: E402

ASR_DIR = ROOT / "data" / "zacatlan_asr"
UPDATED_DIR = ROOT / "data" / "zacatlan_trs_updated_2026-08-14"
OUT = ASR_DIR / "transcription_overlay_2026-08-14.tsv"
MIN_SIM = 0.6  # character-level ratio between Feb and Aug text of the same segment


def stem(name: str) -> str:
    """Recording stem without the edition suffix: ..._2022-05-27-g_ed-2026-02-05.trs -> ..._2022-05-27-g"""
    name = name.rsplit("/", 1)[-1]
    return re.sub(r"_ed-\d{4}-\d{2}-\d{2}.*$", "", re.sub(r"\.trs$", "", name))


def main() -> None:
    updated: dict[str, dict] = {}
    failures = []
    for path in sorted(UPDATED_DIR.glob("*.trs")):
        try:
            doc = trs_lib.parse_trs(path)
        except trs_lib.TranscriptParseError as exc:
            failures.append(str(exc)[:120])
            continue
        index: dict[tuple, list[str]] = {}
        for seg in doc["segments"]:
            index.setdefault((round(seg["start"], 2), round(seg["end"], 2)), []).append(seg["text"])
        updated[stem(path.name)] = index

    rows = []
    for split in ("train", "dev", "test"):
        with (ASR_DIR / f"{split}.tsv").open(encoding="utf-8", newline="") as fh:
            rows += list(csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))

    stats = Counter()
    sims = []
    out_rows = []
    examples = []
    for row in rows:
        rec = stem(row["original_transcription_file"] or "")
        index = updated.get(rec)
        if index is None:
            stats["recording not in update"] += 1
            continue
        try:
            key = (round(float(row["start"]), 2), round(float(row["end"]), 2))
        except (TypeError, ValueError):
            stats["bad time"] += 1
            continue
        cands = index.get(key)
        old = (row["transcription"] or "").strip()
        if not cands:
            stats["no segment at same time"] += 1
            continue
        best = max(cands, key=lambda c: difflib.SequenceMatcher(None, old, c).ratio())
        sim = difflib.SequenceMatcher(None, old, best).ratio()
        if best == old:
            stats["unchanged"] += 1
            continue
        if sim < MIN_SIM:
            stats[f"changed but sim < {MIN_SIM} (rejected)"] += 1
            continue
        stats["corrected"] += 1
        sims.append(sim)
        out_rows.append({"id": row["id"], "transcription": best, "sim": f"{sim:.3f}"})
        if len(examples) < 12:
            examples.append((old, best))

    with OUT.open("w", encoding="utf-8", newline="") as fh:
        fh.write("id\ttranscription\tsim\n")
        for r in out_rows:
            fh.write(f"{r['id']}\t{r['transcription'].replace(chr(9), ' ')}\t{r['sim']}\n")

    print(f"updated transcripts parsed: {len(updated)} (failures: {len(failures)} {failures})")
    print(f"ASR rows: {len(rows)}  " + "  ".join(f"{k}: {v}" for k, v in stats.most_common()))
    if sims:
        sims.sort()
        print(f"similarity of accepted corrections: p10 {sims[len(sims) // 10]:.2f}  "
              f"median {sims[len(sims) // 2]:.2f}")
    for old, new in examples:
        print(f"   FEB: {old[:110]}\n   AUG: {new[:110]}")
    print(f"wrote {len(out_rows)} corrections -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
