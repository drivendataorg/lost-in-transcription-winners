"""Download the MDC-hosted corpora (Zacatlán and Zongolica ASR + transcriptions, Daily Expressions, Common Voice 27) into the data volume with the MDC SDK.

Source: competition code, originally `src/data/ingest_amith_corpora.py`; logic unchanged (comments scrubbed, paths adapted to this archive).

Ingest Amith / Kaltepetlahtol MDC corpora into the `nahuatl-data` Modal Volume.

Downloads happen ON MODAL (the corpora are too big for the local machine). Each entry in
`DATASETS` lands in its own folder on the Volume, with the archive's own layout preserved:

    nahuatl-data (Volume)
      /zongolica_asr/      <- Tequila-Zongolica ASR dataset (Common Voice format, FLAC)
        train.tsv dev.tsv test.tsv clips/*.flac
      /zongolica_trs/      <- Tequila-Zongolica Transcriber (.trs) transcriptions
      /zacatlan_asr/       <- Zacatlán-Tepetzintla ASR dataset (same format as Zongolica)
      /zacatlan_trs/       <- Zacatlán-Tepetzintla .trs transcriptions

Permission: the corpus owner's written license for this competition covers the Zacatlán
and Zongolica corpora.

The full-length raw AUDIO datasets (Zongolica 52.6 GB, Zacatlán 53.9 GB) are deliberately
NOT in the registry: the ASR datasets already contain every transcribed hour, cut from that
audio per speaker channel; the rest is untranscribed and unusable before the Oct 2 close.

Auth: Modal Secret `MDC_API_KEY` (read by the `datacollective` SDK).

Run (set UTF-8 first, or the modal CLI crashes on its own banner in PowerShell):
    $env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"
    modal run src/data/ingest_amith_corpora.py --only zongolica_asr,zongolica_trs
    modal run src/data/ingest_amith_corpora.py --only zongolica_asr --force
"""

from __future__ import annotations

import os
import shutil
from collections import Counter
from pathlib import Path

import modal

APP_NAME = "nahuatl-ingest-amith-corpora"
VOLUME_NAME = "nahuatl-data"
MOUNT = "/data"
STAGING = "/tmp/mdc_staging"

# dest folder -> MDC id + a glob that marks the dataset's content (used to locate the root)
DATASETS: dict[str, dict] = {
    "zongolica_asr": {"id": "cmqzs3yig00eens07hehnewvf", "marker": "train.tsv"},
    "zongolica_trs": {"id": "cmqs1irj8075snr07i69uvzo3", "marker": "*.trs"},
    "zacatlan_asr": {"id": "cmls27zfd0043ma07mxvsz8zg", "marker": "train.tsv"},
    "zacatlan_trs": {"id": "cmlct0jzu01s4nv07023lv3m3", "marker": "*.trs"},
    # Kaltepetlahtol, Highland Puebla (azz), CC-BY-NC-SA-4.0 (downloaded, not used: no transcripts).
    # Forbidden: attempting to identify speakers.
    "pugh_imagedesc": {"id": "cmo29siht00gfo207oj2jrnrd", "marker": "*.json"},
    # Kaltepetlahtol "Daily Expressions in Highland Puebla Nahuatl" (text only, azz,
    # used with the dataset owner's written permission) -> LM text.
    # License CC-BY-SA-4.0, "Forbidden usage: N/A" (MDC page).
    "pugh_daily_expr": {"id": "cmm3vxr6r00bpmk07b7ayxdgx", "marker": "*.tsv"},
    # Common Voice Scripted Speech 27.0 (CC0, MDC, 2026-09-17/18). Read speech. Forbidden:
    # identifying speakers, re-hosting. Marker = CV's validated.tsv (keeps clips/ sibling).
    "cv27_ncx": {"id": "cmu61xf6600mznq07i6cn4vhg", "marker": "validated.tsv"},  # Central Puebla
    "cv27_nlv": {"id": "cmu61xs4300m0o107ydkwxelb", "marker": "validated.tsv"},  # Orizaba
    "cv27_nhi": {"id": "cmu5ohjh200xrmh070vsfabrx", "marker": "validated.tsv"},  # W. Sierra Puebla
    "cv27_mau": {"id": "cmu61fs2z00k8o107c6vucawd", "marker": "validated.tsv"},  # Huautla Mazatec
}

app = modal.App(APP_NAME)
data_vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.12").pip_install("datacollective")


def _content_root(extract_dir: Path, marker: str) -> Path:
    """Common ancestor of every file matching `marker` - keeps sibling folders (clips/)."""
    matches = [p.parent for p in extract_dir.rglob(marker) if p.is_file()]
    if not matches:
        top = sorted(p.relative_to(extract_dir) for p in extract_dir.rglob("*"))[:40]
        raise RuntimeError(f"no '{marker}' under {extract_dir}; first entries: {top}")
    return Path(os.path.commonpath([str(m) for m in matches]))


def _summarize(dest: Path) -> dict:
    files = [p for p in dest.rglob("*") if p.is_file()]
    by_ext = Counter(p.suffix.lower() or "<none>" for p in files)
    size = sum(p.stat().st_size for p in files)
    top = sorted(p.name + ("/" if p.is_dir() else "") for p in dest.iterdir())
    print(f"  [{dest.name}] files={len(files)} size={size / 1e6:.1f} MB by_ext={dict(by_ext)}")
    print(f"  [{dest.name}] top level: {top[:30]}")
    for tsv in sorted(dest.glob("*.tsv"))[:5]:
        with tsv.open(encoding="utf-8", errors="replace") as fh:
            lines = [next(fh, "") for _ in range(3)]
        n = sum(1 for _ in tsv.open(encoding="utf-8", errors="replace"))
        print(f"  [{dest.name}] {tsv.name}: {n} lines; head:")
        for line in lines:
            print("      " + line.rstrip("\n")[:300])
    return {"files": len(files), "mb": round(size / 1e6, 1), "by_ext": dict(by_ext)}


@app.function(
    image=image,
    volumes={MOUNT: data_vol},
    secrets=[modal.Secret.from_name("MDC_API_KEY")],
    timeout=60 * 60 * 2,
    cpu=4.0,
)
def ingest(only: list[str], force: bool = False) -> dict:
    import tarfile
    from importlib.metadata import version

    os.environ["MDC_DOWNLOAD_PATH"] = STAGING
    Path(STAGING).mkdir(parents=True, exist_ok=True)
    from datacollective import download_dataset

    print(f"datacollective version: {version('datacollective')}", flush=True)
    results: dict[str, dict] = {}

    for name in only:
        info = DATASETS[name]
        dest = Path(MOUNT) / name
        if dest.exists() and any(dest.iterdir()) and not force:
            print(f"[skip] {name}: already on the Volume (pass --force to rebuild)", flush=True)
            results[name] = {"skipped": True, **_summarize(dest)}
            continue
        if dest.exists():
            shutil.rmtree(dest)

        stage = Path(STAGING) / name
        shutil.rmtree(stage, ignore_errors=True)
        stage.mkdir(parents=True)
        os.environ["MDC_DOWNLOAD_PATH"] = str(stage)
        print(f"[download] {name} (id={info['id']})", flush=True)
        download_dataset(info["id"], download_directory=str(stage), show_progress=False)

        archives = sorted(stage.rglob("*.tar.gz"))
        if not archives:
            raise RuntimeError(f"no .tar.gz under {stage}: {[p.name for p in stage.iterdir()]}")
        extract_dir = stage / "extracted"
        extract_dir.mkdir()
        for arc in archives:
            print(f"[extract] {arc.name} ({arc.stat().st_size / 1e6:.1f} MB)", flush=True)
            with tarfile.open(arc) as tf:
                tf.extractall(extract_dir, filter="data")

        root = _content_root(extract_dir, info["marker"])
        print(f"[extract] content root: {root.relative_to(extract_dir)}", flush=True)
        shutil.copytree(root, dest, dirs_exist_ok=True)
        data_vol.commit()
        print(f"[commit] {name} -> {dest}", flush=True)
        results[name] = _summarize(dest)
        shutil.rmtree(stage, ignore_errors=True)

    data_vol.commit()
    return results


@app.local_entrypoint()
def main(only: str = "zongolica_asr,zongolica_trs", force: bool = False) -> None:
    names = [n.strip() for n in only.split(",") if n.strip()]
    unknown = [n for n in names if n not in DATASETS]
    if unknown:
        raise SystemExit(f"unknown dataset(s) {unknown}; choose from {sorted(DATASETS)}")
    call = ingest.spawn(names, force)
    print(f"spawned function_call_id = {call.object_id}")
    print(f"result: {call.get()}")
