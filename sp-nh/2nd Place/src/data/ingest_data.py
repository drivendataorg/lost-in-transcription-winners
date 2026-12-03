"""Download the dev set and Tetelancingo corpus from the Mozilla Data Collective SDK into a Modal volume (API key read from a Modal Secret, never stored in code).

Source: competition code, originally `src/data/ingest_data.py`; logic unchanged (comments scrubbed, paths adapted to this archive).

Ingest the two highlighted MDC datasets into a Modal Volume.

Reproducible + clean: this pulls the data from MDC *on Modal* (Modal containers have
network), so nothing is uploaded from the local machine. The result is a persistent
Volume `nahuatl-data` whose layout mirrors the local `DATA/` folder exactly, so the same
paths work here and in later training jobs:

    nahuatl-data (Volume)
      /nahuatl_dev/            <- dev set  (id cmtan0jl3006dnr07hp1a9p2b)
        metadata.tsv
        clips/*.mp3
      /tetelancingo_nahuatl/   <- "West Sierra" corpus (id cmhkl8z2a007rnr07p9bm5kmz)
        corpus.tsv
        audios/*.wav

Auth: uses the Modal Secret named `MDC_API_KEY` (env var `MDC_API_KEY`), which the
`datacollective` SDK reads automatically.

Run:
    modal run src/data/ingest_data.py               # ingest both (idempotent; skips if present)
    modal run src/data/ingest_data.py --force        # re-download even if already present
    modal run src/data/ingest_data.py::verify        # just list what's in the Volume

Note on the SDK version: the MDC SDK warns it may introduce breaking changes on 0.X and
recommends always using the latest, so we install unpinned `datacollective`. The exact
resolved version is printed at run time for the record.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import modal

APP_NAME = "nahuatl-ingest"
VOLUME_NAME = "nahuatl-data"
MOUNT = "/data"
STAGING = "/tmp/mdc_staging"  # ephemeral container disk; archives+extraction land here

# canonical folder name -> (MDC dataset id, manifest filename that marks its root)
DATASETS = {
    "nahuatl_dev": {
        "id": "cmtan0jl3006dnr07hp1a9p2b",
        "manifest": "metadata.tsv",
        "audio_ext": ".mp3",
    },
    "tetelancingo_nahuatl": {  # the "Western Sierra Puebla Nahuatl" highlighted corpus
        "id": "cmhkl8z2a007rnr07p9bm5kmz",
        "manifest": "corpus.tsv",
        "audio_ext": ".wav",
    },
}

app = modal.App(APP_NAME)
data_vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.12").pip_install("datacollective")


def _find_dataset_root(staging: Path, manifest_name: str) -> Path:
    """Return the extracted folder that directly contains `manifest_name`.

    The SDK extracts into a slug-named directory we don't control, so we locate the
    dataset by its manifest file and take the shallowest match as the root.
    """
    matches = [p.parent for p in staging.rglob(manifest_name) if p.is_file()]
    if not matches:
        raise RuntimeError(
            f"no '{manifest_name}' found under {staging} after download "
            f"(contents: {[p.name for p in staging.iterdir()]})"
        )
    return min(matches, key=lambda d: len(d.parts))


def _summarize(dest: Path, info: dict) -> None:
    manifest = dest / info["manifest"]
    n_lines = (
        sum(1 for _ in manifest.open("r", encoding="utf-8", errors="replace"))
        if manifest.exists()
        else 0
    )
    audio = [p for p in dest.rglob("*") if p.suffix.lower() == info["audio_ext"]]
    total = sum(p.stat().st_size for p in dest.rglob("*") if p.is_file())
    print(
        f"  [{dest.name}] manifest={info['manifest']} rows(incl header)={n_lines}  "
        f"audio({info['audio_ext']})={len(audio)}  size={total / 1e6:.1f} MB"
    )


@app.function(
    image=image,
    volumes={MOUNT: data_vol},
    secrets=[modal.Secret.from_name("MDC_API_KEY")],
    timeout=60 * 60,
)
def ingest(force: bool = False) -> None:
    # Point the SDK's download dir at ephemeral disk BEFORE importing it, so its config
    # picks this up regardless of when it reads env.
    os.environ["MDC_DOWNLOAD_PATH"] = STAGING
    Path(STAGING).mkdir(parents=True, exist_ok=True)

    from importlib.metadata import version

    from datacollective import download_dataset

    print(f"datacollective version: {version('datacollective')}")

    for name, info in DATASETS.items():
        dest = Path(MOUNT) / name
        marker = dest / info["manifest"]

        if marker.exists() and not force:
            print(f"[skip] {name}: already present in Volume")
            _summarize(dest, info)
            continue

        if force and dest.exists():
            print(f"[force] removing existing {name} from Volume")
            shutil.rmtree(dest)

        stage = Path(STAGING) / name
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir(parents=True, exist_ok=True)
        os.environ["MDC_DOWNLOAD_PATH"] = str(stage)

        print(f"[download] {name} (id={info['id']}) -> staging {stage}")
        download_dataset(info["id"], enable_logging=True)

        # download_dataset saves a .tar.gz but does NOT extract it (only load_dataset
        # does). Extract it ourselves, then locate the dataset root by its manifest.
        import tarfile

        archives = sorted(stage.rglob("*.tar.gz"))
        if not archives:
            raise RuntimeError(
                f"no .tar.gz found under {stage} after download "
                f"(contents: {[p.name for p in stage.iterdir()]})"
            )
        extract_dir = stage / "extracted"
        extract_dir.mkdir(exist_ok=True)
        for arc in archives:
            print(f"[extract]  {arc.name} ({arc.stat().st_size / 1e6:.1f} MB)")
            with tarfile.open(arc) as tf:
                tf.extractall(extract_dir, filter="data")

        root = _find_dataset_root(extract_dir, info["manifest"])
        print(f"[extract]  found dataset root: {root}")
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copytree(root, dest, dirs_exist_ok=True)

        data_vol.commit()  # persist this dataset before moving to the next
        print(f"[commit]   {name} written to Volume")
        _summarize(dest, info)

        shutil.rmtree(stage, ignore_errors=True)

    data_vol.commit()
    print("\ningest complete.")


@app.function(image=image, volumes={MOUNT: data_vol})
def verify() -> None:
    """List the Volume contents so we can confirm the upload out-of-band."""
    root = Path(MOUNT)
    print(f"Volume '{VOLUME_NAME}' contents under {MOUNT}:")
    for name, info in DATASETS.items():
        dest = root / name
        if not dest.exists():
            print(f"  [MISSING] {name}")
            continue
        _summarize(dest, info)


@app.local_entrypoint()
def main(force: bool = False) -> None:
    ingest.remote(force=force)
