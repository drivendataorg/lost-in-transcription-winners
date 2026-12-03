"""Turn OpenSLR 92 recordings + .trs transcripts into a per-speaker clip set (channel selection, SNR gate).

Source: competition code, originally `src/data/build_openslr92_asr.py`; logic unchanged (comments scrubbed, paths adapted to this archive).

OpenSLR 92 (Cuetzalan, azz) -> clip-level ASR set in Zongolica-compatible TSV format.

Inputs (on the data volume):
    /data/openslr92/manifest/Pueble-Nahuatl-Manifest/Transcriber-files-all-954/*.trs
    /data/openslr92/audio16k/<recording>.flac      (src/data/ingest_openslr92.py::audio, stereo)
Output:
    /data/openslr92_asr/train.tsv + clips/<id>.flac + build_report.json

Per recording:
  * segments from trs_lib.parse_trs (Sync-interval segments, two-speaker <Who> turns split)
  * speaker -> channel from the audio itself: each speaker wears a head mic on one channel,
    so the median (dB_L - dB_R) over that speaker's segments picks their channel; |median|
    < 3 dB (e.g. mono-ish or one mic for both) -> the clip is a mono mix. No metadata needed.
  * clip = segment +/- 0.1 s pad; kept if 0.6-30 s, text non-empty after the azz mapper, and
    the chosen channel is >= 6 dB above the recording's own noise floor (drops silent or
    mis-timed segments).
Text stays in Amith's convention in the TSV; `pipeline_lib.load_amith_cv_rows` maps it with
`amith_to_competition(variety="azz")` (bare n' -> in, v.5).

    modal run --detach src/data/build_openslr92_asr.py
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

import pipeline_lib as lib
import trs_lib

app = modal.App("nahuatl-build-openslr92-asr")
data_vol = modal.Volume.from_name(lib.DATA_VOLUME)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libsndfile1")
    .pip_install("numpy", "soundfile")
    .add_local_python_source("pipeline_lib", "trs_lib")
)

TRS_DIR = f"{lib.DATA_MOUNT}/openslr92/manifest/Pueble-Nahuatl-Manifest/Transcriber-files-all-954"
AUDIO_DIR = f"{lib.DATA_MOUNT}/openslr92/audio16k"
OUT = f"{lib.DATA_MOUNT}/openslr92_asr"
PAD, MIN_S, MAX_S = 0.1, 0.6, 30.0


def _db(x) -> float:
    import numpy as np

    return float(10 * np.log10(np.mean(np.square(x, dtype="float64")) + 1e-10))


def process_recording(trs_path: str) -> dict:
    import numpy as np
    import soundfile as sf

    parsed = trs_lib.parse_trs(trs_path)
    stem = parsed["audio_filename"] or Path(trs_path).stem.split("_ed-")[0]
    audio_path = Path(AUDIO_DIR) / f"{stem}.flac"
    if not audio_path.exists():
        alt = Path(AUDIO_DIR) / f"{Path(trs_path).stem.split('_ed-')[0]}.flac"
        if not alt.exists():
            return {"trs": Path(trs_path).name, "status": "no_audio", "rows": []}
        audio_path, stem = alt, alt.stem
    audio, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    n_ch = audio.shape[1]
    total = audio.shape[0] / sr

    # noise floor: 10th percentile of 0.5 s frame energies (per channel)
    frame = sr // 2
    floors = []
    for ch in range(n_ch):
        x = audio[: len(audio) // frame * frame, ch].reshape(-1, frame)
        energies = 10 * np.log10(np.mean(x.astype("float64") ** 2, axis=1) + 1e-10)
        floors.append(float(np.percentile(energies, 10)))

    segs = [s for s in parsed["segments"] if s["end"] <= total + 0.5]
    # speaker -> channel by median inter-channel level difference
    channel_of: dict[str, int | None] = {}
    if n_ch == 2:
        diffs: dict[str, list[float]] = {}
        for s in segs:
            a, b = int(s["start"] * sr), int(min(s["end"], total) * sr)
            if b - a < sr // 2:
                continue
            diffs.setdefault(s["speaker"], []).append(_db(audio[a:b, 0]) - _db(audio[a:b, 1]))
        for spk, values in diffs.items():
            med = float(np.median(values))
            channel_of[spk] = (0 if med > 0 else 1) if abs(med) >= 3.0 else None
    rows, drops = [], {"short_long": 0, "quiet": 0, "empty_text": 0}
    pack_parts, pack_index, offset = [], {}, 0
    pack_file = Path(OUT) / "packs" / f"{stem}.npy"
    for i, s in enumerate(segs):
        start, end = max(0.0, s["start"] - PAD), min(total, s["end"] + PAD)
        dur = end - start
        if not (MIN_S <= dur <= MAX_S):
            drops["short_long"] += 1
            continue
        if not lib.amith_to_competition(s["text"], variety="azz").strip():
            drops["empty_text"] += 1
            continue
        ch = channel_of.get(s["speaker"]) if n_ch == 2 else 0
        a, b = int(start * sr), int(end * sr)
        clip = audio[a:b, ch] if ch is not None else audio[a:b].mean(axis=1)
        floor = floors[ch] if ch is not None else max(floors)
        if _db(clip) < floor + 6.0:
            drops["quiet"] += 1
            continue
        clip_id = f"{stem}_{int(s['start'] * 1000):08d}_{s['speaker']}"
        dest = Path(OUT) / "clips" / f"{clip_id}.flac"
        dest.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(dest), clip, sr, subtype="PCM_16", format="FLAC")
        # same samples, packed per recording: small-file reads on the volume are slow, so
        # the trainer loads these ~957 big files instead of ~100k FLACs
        clip16 = np.clip(np.round(clip * 32767), -32768, 32767).astype("int16")
        pack_parts.append(clip16)
        pack_index[str(dest)] = [str(pack_file), offset, offset + len(clip16)]
        offset += len(clip16)
        speaker_name = parsed["speakers"].get(s["speaker"], s["speaker"])
        rows.append({
            "id": clip_id, "start": round(start, 3), "end": round(end, 3),
            "transcription": s["text"].replace("\t", " "),
            "original_transcription_file": Path(trs_path).name,
            "audio_path": f"clips/{clip_id}.flac",
            "speaker": trs_lib.initials(speaker_name) or s["speaker"],
            "channel": {0: "L", 1: "R", None: "mix"}[ch] if n_ch == 2 else "mono",
            "overlap": int(bool(s.get("overlap"))),
        })
    if pack_parts:
        pack_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(pack_file, np.concatenate(pack_parts))
    return {"trs": Path(trs_path).name, "status": "ok", "rows": rows, "drops": drops,
            "pack_index": pack_index,
            "channels": n_ch, "hours": total / 3600,
            "channel_of": {k: v for k, v in channel_of.items()}}


@app.function(image=image, volumes={lib.DATA_MOUNT: data_vol}, timeout=60 * 60 * 3,
              cpu=32.0, memory=65536)
def build(limit: int = 0, workers: int = 30) -> dict:
    import csv
    from collections import Counter
    from concurrent.futures import ProcessPoolExecutor

    trs_files = sorted(str(p) for p in Path(TRS_DIR).glob("*.trs"))
    if limit:
        trs_files = trs_files[:limit]
    n_audio = len(list(Path(AUDIO_DIR).glob("*.flac")))
    print(f"[build] {len(trs_files)} trs, {n_audio} flac on volume", flush=True)
    results = []
    with ProcessPoolExecutor(workers) as pool:
        for i, res in enumerate(pool.map(process_recording, trs_files, chunksize=2), 1):
            results.append(res)
            if i % 50 == 0:
                print(f"[build] {i}/{len(trs_files)} recordings, "
                      f"{sum(len(r['rows']) for r in results)} clips", flush=True)
    rows = [row for r in results for row in r["rows"]]
    out = Path(OUT)
    out.mkdir(parents=True, exist_ok=True)
    fields = ["id", "start", "end", "transcription", "original_transcription_file",
              "audio_path", "speaker", "channel", "overlap"]
    with (out / "train.tsv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, delimiter="\t",
                                quoting=csv.QUOTE_NONE, escapechar="\\")
        writer.writeheader()
        writer.writerows(rows)
    pack_index = {k: v for r in results for k, v in r.get("pack_index", {}).items()}
    (out / "pack_index.json").write_text(json.dumps(pack_index), encoding="utf-8")
    drops = Counter()
    for r in results:
        drops.update(r.get("drops", {}))
    report = {
        "recordings": len(results),
        "status": dict(Counter(r["status"] for r in results)),
        "clips": len(rows),
        "hours": round(sum(r["end"] - r["start"] for r in rows) / 3600, 2),
        "recording_hours": round(sum(r.get("hours", 0) for r in results), 1),
        "drops": dict(drops),
        "channels": dict(Counter(r["channel"] for r in rows)),
        "speakers": len({r["speaker"] for r in rows}),
        "no_audio": [r["trs"] for r in results if r["status"] == "no_audio"][:30],
    }
    (out / "build_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    data_vol.commit()
    print(json.dumps(report, indent=1), flush=True)
    return report


@app.local_entrypoint()
def main(limit: int = 0, wait: bool = False) -> None:
    # spawn: a detached app keeps running when the local client exits; a .remote() call is
    # cancelled with it (lost the first full build that way).
    if wait:
        print(build.remote(limit=limit))
    else:
        print(f"spawned {build.spawn(limit=limit).object_id}")
