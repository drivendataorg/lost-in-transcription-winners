"""Merge a Whisper LoRA adapter and convert it to CTranslate2 int8_float16 for faster-whisper.

Source: competition code, originally `src/train/package_submission.py`; logic unchanged (comments scrubbed, paths adapted to this archive).

Stage 4/4 - merge the LoRA adapter and convert to CTranslate2 for submission.

The competition runtime has **no network access**, so all weights must ship inside
submission.zip. The S01 submission's `asr.py` auto-loads a CTranslate2 model from
`assets/faster_whisper/`, so this stage produces exactly that directory.

Pipeline:
  1. load base Whisper + the run's LoRA adapter, `merge_and_unload()` into plain weights
  2. save merged HF model + processor
  3. `ct2-transformers-converter` -> CTranslate2 format (quantized)
  4. copy the tokenizer/preprocessor files faster-whisper needs
  5. write to the ckpt Volume, ready to download

ctranslate2 is pinned to **4.8.2** to match the competition runtime exactly - a model
converted by a newer converter may not load in the runtime's older ctranslate2.

Run (later):
    modal run src/train/package_submission.py --run-id <run_id>
    modal run src/train/package_submission.py --run-id <run_id> --quantization int8_float16
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import modal

import pipeline_lib as lib

app = modal.App("nahuatl-package")

ckpt_vol = modal.Volume.from_name(lib.CKPT_VOLUME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .pip_install(
        # same versions as the Whisper training image (not recorded for packaging itself)
        "torch==2.14.0",
        "transformers==4.57.6",
        "peft==0.21.1",
        "accelerate==1.15.0",
        # match the runtime's pinned versions so the artifact is guaranteed loadable there
        "ctranslate2==4.8.2",
        "faster-whisper==1.2.1",
        "numpy",
    )
    .add_local_python_source("pipeline_lib")
)

# faster-whisper needs these alongside model.bin
COPY_FILES = ["tokenizer.json", "preprocessor_config.json"]


@app.function(
    image=image,
    gpu="A10G",  # only needed to load/merge weights; no training here
    cpu=4.0,
    memory=32768,
    volumes={lib.CKPT_MOUNT: ckpt_vol},
    timeout=60 * 60,
)
def package(run_id: str, checkpoint: str = "best", quantization: str = "float16") -> dict:
    os.environ.setdefault("HF_HOME", lib.HF_CACHE)

    import torch
    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    run_dir = Path(lib.RUNS_ROOT) / run_id
    adapter_dir = run_dir / checkpoint
    if not (adapter_dir / "adapter_config.json").exists():
        raise FileNotFoundError(f"no adapter at {adapter_dir}")

    config_path = run_dir / "config.json"
    model_id = "openai/whisper-large-v3-turbo"
    if config_path.exists():
        model_id = json.loads(config_path.read_text(encoding="utf-8")).get("model_id", model_id)
    lib.log(f"[package] run={run_id} checkpoint={checkpoint} base={model_id} q={quantization}")

    # ---- 1/2: merge adapter into base weights -----------------------------
    lib.log("[merge] loading base model...")
    processor = WhisperProcessor.from_pretrained(
        model_id, language="spanish", task="transcribe", cache_dir=lib.HF_CACHE
    )
    model = WhisperForConditionalGeneration.from_pretrained(model_id, cache_dir=lib.HF_CACHE)
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.generation_config.forced_decoder_ids = None

    lib.log(f"[merge] applying adapter {adapter_dir}")
    model = PeftModel.from_pretrained(model, str(adapter_dir))
    model = model.merge_and_unload()  # -> plain Whisper weights, LoRA folded in
    model = model.to(torch.float16)

    merged_dir = Path("/tmp/merged_hf")
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merged_dir.mkdir(parents=True)
    lib.log(f"[merge] saving merged model -> {merged_dir}")
    model.save_pretrained(str(merged_dir), safe_serialization=True)
    processor.save_pretrained(str(merged_dir))
    del model
    torch.cuda.empty_cache()

    saved = sorted(p.name for p in merged_dir.iterdir())
    lib.log(f"[merge] merged dir contains: {saved}")

    # ---- 3: convert to CTranslate2 ---------------------------------------
    ct2_dir = Path("/tmp/ct2_model")
    if ct2_dir.exists():
        shutil.rmtree(ct2_dir)
    present = [f for f in COPY_FILES if (merged_dir / f).exists()]
    command = [
        "ct2-transformers-converter",
        "--model", str(merged_dir),
        "--output_dir", str(ct2_dir),
        "--quantization", quantization,
        "--force",
    ]
    if present:
        command += ["--copy_files", *present]
    lib.log(f"[ct2] {' '.join(command)}")
    result = subprocess.run(command, capture_output=True, text=True, timeout=1800)
    if result.returncode != 0:
        lib.log(f"[ct2] STDOUT: {result.stdout[-2000:]}")
        lib.log(f"[ct2] STDERR: {result.stderr[-2000:]}")
        raise RuntimeError(f"ct2 conversion failed (exit {result.returncode})")
    lib.log("[ct2] conversion OK")

    # ---- 4: make sure every file faster-whisper wants is present ----------
    for name in COPY_FILES:
        source, target = merged_dir / name, ct2_dir / name
        if source.exists() and not target.exists():
            shutil.copy2(source, target)
            lib.log(f"[ct2] copied missing {name}")

    files = sorted(ct2_dir.iterdir())
    total = sum(p.stat().st_size for p in files if p.is_file())
    lib.log(f"[ct2] output ({total / 1e6:.1f} MB):")
    for p in files:
        lib.log(f"    {p.name:32s} {p.stat().st_size / 1e6:9.2f} MB")

    # ---- 5: publish to the Volume FIRST -----------------------------------
    # Publish before verifying: the converted model is the expensive artifact, and a
    # verify failure is usually environmental (CUDA/cuBLAS) rather than a bad model.
    out_dir = run_dir / "submission_assets" / "faster_whisper"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ct2_dir, out_dir)
    ckpt_vol.commit()
    lib.log(f"[publish] committed -> {out_dir}")

    # ---- 6: try loading through faster-whisper on both devices ------------
    # Informational, never fatal. NOTE: ctranslate2 4.8.2 links against cuBLAS 12 while
    # the competition runtime ships CUDA 13 (torch 2.11.0+cu130), so a GPU load can fail
    # with "libcublas.so.12 not found". asr.py therefore falls back to CPU at inference.
    import numpy as np

    from faster_whisper import WhisperModel

    verify: dict[str, str] = {}
    for device, compute in (("cuda", "float16"), ("cpu", "int8")):
        if device == "cuda" and not torch.cuda.is_available():
            verify[device] = "skipped (no cuda)"
            continue
        try:
            check = WhisperModel(
                str(ct2_dir), device=device, compute_type=compute, local_files_only=True
            )
            segments, info = check.transcribe(
                np.zeros(16000 * 2, dtype="float32"), language="es", beam_size=1
            )
            _ = list(segments)  # force the generator so decoding really runs
            verify[device] = f"OK (lang={info.language})"
            del check
        except Exception as exc:  # noqa: BLE001 - environmental, not a bad artifact
            verify[device] = f"FAILED: {type(exc).__name__}: {str(exc)[:160]}"
        lib.log(f"[verify] {device}: {verify[device]}")

    if all(v.startswith("FAILED") for v in verify.values()):
        raise RuntimeError(f"model unloadable on every device: {verify}")

    summary = {
        "run_id": run_id,
        "checkpoint": checkpoint,
        "base_model": model_id,
        "quantization": quantization,
        "total_mb": round(total / 1e6, 1),
        "files": [p.name for p in files],
        "volume_path": str(out_dir),
        "verify": verify,
    }
    lib.write_json(run_dir / f"package_{quantization}.json", summary)
    ckpt_vol.commit()
    lib.log(f"[done] {summary}")
    return summary


@app.local_entrypoint()
def main(run_id: str, checkpoint: str = "best", quantization: str = "float16") -> None:
    # spawn(), not remote() - see the project notes: .remote() is
    # cancelled ~2 min after the caller disconnects even under --detach.
    call = package.spawn(run_id=run_id, checkpoint=checkpoint, quantization=quantization)
    print(f"spawned function_call_id = {call.object_id}")
    result = call.get()
    print(json.dumps(result, indent=2))
    print(
        "\nNext: download the assets and build the zip:\n"
        f"  modal volume get nahuatl-ckpts "
        f"runs/{run_id}/submission_assets/faster_whisper "
        f"SUBMIT-FILES/REAL-SUBMIT/submission/assets/ --force\n"
        "  python build_zip.py"
    )
