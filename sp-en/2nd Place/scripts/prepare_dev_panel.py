"""Copy the official dev download to a standalone competition-format evaluation folder."""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data/raw/enspa_dev"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("output exists; choose a fresh directory")
    metadata = a.data_dir / "metadata.tsv"
    with metadata.open(encoding="utf-8-sig", newline="") as f:
        # Evaluation uses the historical official-reference TSV quoting convention.
        # Training manifests intentionally use QUOTE_NONE; keep those roles separate.
        rows = list(csv.DictReader(f, delimiter="\t"))
    ids = [r["audio_filename"] for r in rows]
    if len(rows) != 155 or len(set(ids)) != 155:
        p.error("expected all 155 unique official dev clips")
    for name in ids:
        if Path(name).name != name or "\\" in name or not (a.data_dir / "clips" / name).is_file():
            p.error("missing or unsafe audio filename")
    import soundfile as sf
    durations = {n: float(sf.info(a.data_dir / "clips" / n).duration) for n in ids}
    (a.out / "clips").mkdir(parents=True)
    for name in ids:
        shutil.copyfile(a.data_dir / "clips" / name, a.out / "clips" / name)
    for name, fields, values in [
        ("test_metadata.csv", ["audio_filename", "file_duration_seconds", "language"],
         [{"audio_filename": r["audio_filename"], "file_duration_seconds": durations[r["audio_filename"]], "language": r["language"]} for r in rows]),
        ("references.csv", ["audio_filename", "transcript"],
         [{"audio_filename": r["audio_filename"], "transcript": r["transcript"]} for r in rows]),
    ]:
        with (a.out / name).open("w", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(values)
    result = {"clips": 155, "role": "dev-seen", "physical_audio_copies": True,
              "raw_metadata_sha256": hashlib.sha256(metadata.read_bytes()).hexdigest(),
              "caveat": "seen in final training; diagnostic only, not private test"}
    (a.out / "provenance.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
