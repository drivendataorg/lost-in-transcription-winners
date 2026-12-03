#!/usr/bin/env python3
"""Build the three CSV manifests used to fine-tune the omniASR CTC member (omni-ctc-1b-spen-oall).

    python src/data/build_omni_manifests.py \
        --segments data/processed/miami_segments.csv --miami16k data/interim/miami16k \
        --dev-dir data/raw/enspa_dev --dev16k data/interim/dev16k --out data/processed/manifests

Writes miami_train.csv (Miami minus the 4 hold-out conversations), holdout.csv (the 4 hold-out conversations,
564 segments) and comp_dev_spen.csv (the 155 dev clips, resampled to 16 kHz FLAC in --dev16k).
Audio paths are written with the `AUDIO/` prefix, exactly like the manifests uploaded with the original training job;
train_omni.sh replaces it with the real audio root. Targets = official scorer normaliser (case kept) + the `I` rule.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "training"))
sys.path.insert(0, str(HERE.parents[1] / "inference"))

FIELDS = ["utt_id", "path", "text_raw", "text", "language", "speaker", "convo_id", "source", "split", "duration"]


def target(raw: str) -> str:
    from lit_nah.textnorm import training_target
    from postproc import post_i

    return post_i(training_target(raw, lowercase=False))


def duration(p: Path) -> float:
    import soundfile as sf

    return round(sf.info(str(p)).duration, 3)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--segments", type=Path, required=True)
    ap.add_argument("--miami16k", type=Path, required=True)
    ap.add_argument("--dev-dir", type=Path, required=True, help="folder with metadata.tsv and clips/")
    ap.add_argument("--dev16k", type=Path, required=True, help="output folder for 16 kHz FLAC copies of the dev clips")
    ap.add_argument("--holdout", type=Path, default=HERE.parents[2] / "configs/miami_holdout_convos.txt")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    import soundfile as sf
    from lit_nah.audio import load_audio

    holdout = set(a.holdout.read_text(encoding="utf-8").split())
    a.out.mkdir(parents=True, exist_ok=True)
    train, ho = [], []
    for r in csv.DictReader(open(a.segments, encoding="utf-8")):
        f = a.miami16k / f"{r['seg_id']}.flac"
        if not f.is_file():
            if float(r["end_s"]) - float(r["start_s"]) < 0.5:
                continue
            raise FileNotFoundError(f"missing Miami audio: {f}")
        row = {"utt_id": r["seg_id"], "path": f"AUDIO/miami16k/{r['seg_id']}.flac", "text_raw": r["text"],
               "text": target(r["text"]), "language": "enspa", "speaker": "", "convo_id": r["convo_id"],
               # The reference manifests used annotated segment length. One decoded cut
               # (maria10_0090) is 52 ms shorter at the end of the source recording.
               "source": "miami", "split": "holdout" if r["convo_id"] in holdout else "train",
               "duration": round(float(r["end_s"]) - float(r["start_s"]), 3)}
        (ho if r["convo_id"] in holdout else train).append(row)

    a.dev16k.mkdir(parents=True, exist_ok=True)
    dev = []
    # Historical preparation treated quotes in the TSV as literal characters.
    for r in csv.DictReader(open(a.dev_dir / "metadata.tsv", encoding="utf-8-sig"), delimiter="\t", quoting=csv.QUOTE_NONE):
        stem = Path(r["audio_filename"]).stem
        dst = a.dev16k / f"{stem}.flac"
        if not dst.exists():
            sf.write(str(dst), load_audio(a.dev_dir / "clips" / r["audio_filename"]), 16000, format="FLAC")
        dev.append({"utt_id": stem, "path": f"AUDIO/dev16k/{stem}.flac", "text_raw": r.get("transcript", ""),
                    "text": target(r.get("transcript", "")), "language": r.get("language", ""),
                    "speaker": r.get("speaker", ""), "convo_id": r.get("convo_id", ""), "source": "comp_dev",
                    "split": "dev", "duration": duration(dst)})

    for name, rows in (("miami_train.csv", train), ("holdout.csv", ho), ("comp_dev_spen.csv", dev)):
        with open(a.out / name, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        print(f"{name}: {len(rows)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
