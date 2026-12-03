"""End-to-end rehearsal of main.py against a fake /code_execution tree in the pinned image.

Source: competition code, originally `src/eval/e2e_main.py`; logic unchanged (comments scrubbed, paths adapted to this archive).

End-to-end run of a submission folder's UNMODIFIED main.py + asr.py in the runtime-pinned
image, against a fake /code_execution built from dev clips (weights come from the volume, so
nothing multi-GB is uploaded).

    modal run src/eval/e2e_main.py --src submission \
        --assets final5 --smoke --n 5 --language blank
    modal run src/eval/e2e_main.py --src submission \
        --assets final5 --n 40 --language blank

--language: "dev" (azz/nhi/nhw from dev metadata), "blank" (empty column, what S06 saw),
or any literal string applied to every row.
"""

from __future__ import annotations

from pathlib import Path

import modal

import pipeline_lib as lib

app = modal.App("nahuatl-e2e-main")
data_vol = modal.Volume.from_name(lib.DATA_VOLUME)
ckpt_vol = modal.Volume.from_name(lib.CKPT_VOLUME)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential", "cmake", "libboost-all-dev", "libeigen3-dev",
                 "zlib1g-dev", "ffmpeg", "libsndfile1")
    .pip_install("numpy>=2.3,<2.5", "cython>=3.0.0", "setuptools", "wheel")
    .run_commands("pip install --no-build-isolation kenlm==0.3.0")
    .pip_install("torch==2.11.0", "transformers==4.57.6", "safetensors", "scipy",
                 "soundfile", "librosa", "pandas", "jiwer", "pyctcdecode==0.5.0",
                 "ctranslate2==4.8.2", "faster-whisper==1.2.1")
    # ctranslate2 4.8.2 needs cuBLAS 12 / cuDNN 9 at runtime (the platform image resolves it;
    # S01 ran cuda/float16) -> mirror that here
    .pip_install("nvidia-cublas-cu12", "nvidia-cudnn-cu12==9.*")
    .env({"LD_LIBRARY_PATH": "/usr/local/lib/python3.12/site-packages/nvidia/cublas/lib:"
                             "/usr/local/lib/python3.12/site-packages/nvidia/cudnn/lib"})
    .add_local_python_source("pipeline_lib")
)


def _edge_cases(clips_dir: Path, dev_clips: list[Path]) -> list[str]:
    """Synthetic robustness inputs: silence, near-empty, 3-minute, stereo 44.1 kHz WAV,
    Opus (WhatsApp codec), corrupt bytes. Returns their filenames."""
    import subprocess

    import numpy as np
    import soundfile as sf

    names = []
    sf.write(clips_dir / "edge_silence.wav", np.zeros(3 * 16000, dtype=np.float32), 16000)
    sf.write(clips_dir / "edge_tiny.wav", (np.random.default_rng(0).standard_normal(800) * 0.01)
             .astype(np.float32), 16000)
    names += ["edge_silence.wav", "edge_tiny.wav"]
    concat = clips_dir / "_concat.txt"
    concat.write_text("".join(f"file '{p}'\n" for p in dev_clips[:12]))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(concat),
                    "-t", "180", "-ac", "1", "-ar", "16000", str(clips_dir / "edge_long.mp3")], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(dev_clips[0]), "-ac", "2", "-ar", "44100",
                    str(clips_dir / "edge_stereo44k.wav")], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(dev_clips[1]), "-c:a", "libopus",
                    "-b:a", "16k", str(clips_dir / "edge_opus.ogg")], check=True)
    (clips_dir / "edge_corrupt.mp3").write_bytes(np.random.default_rng(1).bytes(20000))
    concat.unlink()
    return names + ["edge_long.mp3", "edge_stereo44k.wav", "edge_opus.ogg", "edge_corrupt.mp3"]


@app.function(image=image, gpu="A100-80GB", cpu=8.0, memory=98304, timeout=60 * 60,
              volumes={lib.DATA_MOUNT: data_vol.read_only(), lib.CKPT_MOUNT: ckpt_vol})
def run(files: dict, assets: str, smoke: bool, n: int, language: str, edge: bool = False,
        extra_assets: str = "") -> dict:
    import csv
    import json
    import os
    import subprocess
    import time

    root = Path("/tmp/code_execution")
    src, data, sub = root / "src", root / "data", root / "submission"
    for d in (src / "assets", data / "clips", sub):
        d.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (src / name).parent.mkdir(parents=True, exist_ok=True)
        (src / name).write_text(text, encoding="utf-8")
    cfg = json.loads((src / "assets/ensemble.json").read_text(encoding="utf-8"))
    vol_assets = Path(f"{lib.CKPT_MOUNT}/submission_assets/{assets}")
    import shutil

    extra_root = Path(f"{lib.CKPT_MOUNT}/submission_assets/{extra_assets}") if extra_assets else None
    for m in cfg["members"]:  # local disk, like the unzipped submission on the platform
        m_src = vol_assets / m["dir"]
        if not m_src.exists() and extra_root is not None:
            m_src = extra_root / m["dir"]
        shutil.copytree(m_src, src / "assets" / m["dir"])
    # LMs copied to local disk like on the platform (kenlm mmap/msync on the volume FUSE
    # mount is not representative)
    shutil.copytree(vol_assets / "kenlm", src / "assets/kenlm")
    for tv in cfg.get("text_voters", []):  # e.g. Whisper CT2 dir, from the asset tree or its source
        tv_src = vol_assets / tv["dir"]
        if not tv_src.exists() and extra_assets:
            tv_src = Path(f"{lib.CKPT_MOUNT}/submission_assets/{extra_assets}") / tv["dir"]
        if not tv_src.exists():
            tv_src = Path(lib.CKPT_MOUNT) / tv["source"]
        shutil.copytree(tv_src, src / "assets" / tv["dir"])

    meta = list(csv.DictReader(open(f"{lib.DATA_MOUNT}/nahuatl_dev/metadata.tsv", encoding="utf-8"),
                               delimiter="\t"))
    if not Path(f"{lib.DATA_MOUNT}/nahuatl_dev/metadata.tsv").exists():
        raise SystemExit("dev metadata missing")
    rows = meta[:: max(1, len(meta) // n)][:n]
    with open(data / "test_metadata.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["audio_filename", "file_duration_seconds", "language"])
        for r in rows:
            os.symlink(Path(lib.DEV_CLIPS) / r["audio_filename"], data / "clips" / r["audio_filename"])
            lang = {"dev": r["language"], "blank": ""}.get(language, language)
            w.writerow([r["audio_filename"], 0, lang])
        edge_names = _edge_cases(data / "clips", [Path(lib.DEV_CLIPS) / r["audio_filename"]
                                                  for r in rows]) if edge else []
        for name in edge_names:
            w.writerow([name, 0, "" if language == "blank" else language])
    env = {**os.environ, "LIT_ROOT": str(root), "LIT_ASSETS": str(src / "assets"),
           "LOST_IN_TRANSCRIPTION_IS_SMOKE": "1" if smoke else "0"}
    t0 = time.monotonic()
    proc = subprocess.run([sys_python(), str(src / "main.py")], cwd=root, env=env,
                          capture_output=True, text=True)
    secs = time.monotonic() - t0
    out_csv = (sub / "submission.csv").read_text(encoding="utf-8") if (sub / "submission.csv").exists() else ""
    import pandas as pd
    import io

    pred = pd.read_csv(io.StringIO(out_csv)).fillna("") if out_csv else pd.DataFrame()
    wer = None
    edge_out = {}
    if len(pred):
        ref = {r["audio_filename"]: r for r in rows}
        dev_pred = pred[pred["audio_filename"].isin(ref)]
        val_rows = [{"id": f, "variety": ref[f]["language"], "text": ref[f]["transcript"]}
                    for f in dev_pred["audio_filename"]]
        b = lib.wer_breakdown(val_rows, list(dev_pred["transcript"]))
        wer = lib.reweighted_wer(b)["reweighted_wer"]
        edge_out = {f: t[:80] for f, t in zip(pred["audio_filename"], pred["transcript"])
                    if f.startswith("edge_")}
    expected = len(rows) + len(edge_names)
    return {"exit": proc.returncode, "secs": round(secs, 1), "rows": len(pred), "expected_rows": expected,
            "empty": int((pred["transcript"].str.strip() == "").sum()) if len(pred) else None,
            "reweighted_in_train_dev": wer, "edge_outputs": edge_out,
            "stdout": proc.stdout[-6000:], "stderr": proc.stderr[-3000:]}


def sys_python() -> str:
    import sys

    return sys.executable


@app.local_entrypoint()
def main(src: str, assets: str, smoke: bool = False, n: int = 5, language: str = "blank",
         edge: bool = False, extra_assets: str = "") -> None:
    base = Path(src)
    files = {"main.py": (base / "main.py").read_text(encoding="utf-8"),
             "asr.py": (base / "asr.py").read_text(encoding="utf-8"),
             "assets/ensemble.json": (base / "assets/ensemble.json").read_text(encoding="utf-8")}
    res = run.remote(files, assets, smoke, n, language, edge, extra_assets)
    print(res.pop("stdout"))
    print("--- stderr (tail) ---\n" + res.pop("stderr")[-1500:])
    print(res)
