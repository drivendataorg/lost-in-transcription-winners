"""Score a submission.csv against references with the competition metric.

    python scripts/score.py --pred outputs/submission.csv --ref data/data/metadata.tsv

--ref is the dev set's metadata.tsv (audio_filename, transcript, language, ...) or any
csv/tsv with audio_filename + transcript columns. Prints corpus WER after the official
`normalize_text()` (a verbatim copy of the runtime's score.py, in src/data/pipeline_lib.py),
plus per-variety WER and the variety-reweighted WER used throughout development when a
`language` column with azz/nhi/nhw is present.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "data"))


def read_table(path: Path) -> list[dict]:
    delimiter = "\t" if path.suffix == ".tsv" else ","
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh, delimiter=delimiter))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--ref", type=Path, required=True)
    args = parser.parse_args()

    import jiwer

    import pipeline_lib as lib

    pred = {r["audio_filename"]: r.get("transcript", "") for r in read_table(args.pred)}
    refs = read_table(args.ref)
    missing = [r["audio_filename"] for r in refs if r["audio_filename"] not in pred]
    if missing:
        print(f"WARNING {len(missing)} reference clips have no prediction (scored as empty)")
    # same computation as the runtime's score.py: jiwer.wer over all normalized pairs
    ref_text = [lib.normalize_text(r["transcript"]) for r in refs]
    hyp_text = [lib.normalize_text(pred.get(r["audio_filename"], "")) for r in refs]
    try:
        wer = jiwer.wer(ref_text, hyp_text)
        print(f"corpus WER ({len(refs)} clips, official computation): {wer:.4f}")
    except ValueError:  # jiwer rejects empty references; drop them
        keep = [i for i, t in enumerate(ref_text) if t.strip()]
        wer = jiwer.wer([ref_text[i] for i in keep], [hyp_text[i] for i in keep])
        print(f"corpus WER ({len(keep)} clips with non-empty references): {wer:.4f}")

    if refs and "language" in refs[0]:
        rows = [{"id": r["audio_filename"], "variety": r["language"], "text": r["transcript"]}
                for r in refs]
        breakdown = lib.wer_breakdown(rows, [pred.get(r["audio_filename"], "") for r in refs])
        for variety, stats in sorted(breakdown["by_variety"].items()):
            print(f"  {variety}: WER {stats['wer']:.4f} ({stats['n']} clips)")
        print(f"variety-reweighted WER: {lib.reweighted_wer(breakdown)['reweighted_wer']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
