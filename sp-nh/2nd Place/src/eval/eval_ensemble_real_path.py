"""Held-out real-path evaluation: run the exact submission asr.py in a runtime-pinned image and assemble the submission assets.

Source: competition code, originally `src/eval/eval_ensemble_real_path.py`; logic unchanged (comments scrubbed, paths adapted to this archive).

Real-path check of the ENSEMBLE submission backend (submission/asr.py in this repo) in a runtime-pinned image, and assembly of its assets.

Image mirrors the competition runtime pins that matter: torch 2.11, transformers 4.57.6,
pyctcdecode 0.5.0, kenlm 0.3.0, numpy>=2.3 (the runtime's pyctcdecode override), no
fairseq2. Assets are assembled on the ckpt volume under /ckpts/submission_assets/<tag>/
exactly as they will sit in the zip, so the same folder is downloaded for packaging.

    modal run src/eval/eval_ensemble_real_path.py --tag val4 \
        --members "3b=20260930-022019_86ffa6@avg:0.5,1b51=20260930-022022_9c758e@avg:0.5,..."
        --lm-dir recipe_51b4b431_fulltext_daily10 --recipe-id recipe_51b4b431
    (--no-eval: only assemble assets, e.g. for final all-dev models that have no held-out val)
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import modal

import pipeline_lib as lib

app = modal.App("nahuatl-eval-ensemble-real-path")
data_vol = modal.Volume.from_name(lib.DATA_VOLUME)
ckpt_vol = modal.Volume.from_name(lib.CKPT_VOLUME)
ROOT = Path(__file__).resolve().parents[1]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential", "cmake", "libboost-all-dev", "libeigen3-dev",
                 "zlib1g-dev", "ffmpeg", "libsndfile1")
    .pip_install("numpy>=2.3,<2.5", "cython>=3.0.0", "setuptools", "wheel")
    .run_commands("pip install --no-build-isolation kenlm==0.3.0")
    .pip_install("torch==2.11.0", "transformers==4.57.6", "safetensors", "scipy",
                 "soundfile", "librosa", "pandas", "jiwer", "pyctcdecode==0.5.0",
                 "ctranslate2==4.8.2", "faster-whisper==1.2.1")
    # ctranslate2 4.8.2 dlopens libcublas.so.12 / cuDNN 9 (torch cu130 only ships CUDA-13
    # libs); the competition runtime resolves it (S01: cuda/float16). Mirror that here.
    .pip_install("nvidia-cublas-cu12", "nvidia-cudnn-cu12==9.*")
    .env({"LD_LIBRARY_PATH": "/usr/local/lib/python3.12/site-packages/nvidia/cublas/lib:"
                             "/usr/local/lib/python3.12/site-packages/nvidia/cudnn/lib"})
    .add_local_python_source("pipeline_lib")
    .add_local_file(str(ROOT.parent / "submission" / "asr.py"), "/sub/asr.py")
)

LM_MAP = {"azz": "azz_o4.arpa", "nhi": "nhi_o4.arpa", "nhw": "all_o4.arpa",
          "default": "all_o4.arpa"}


@app.function(image=image, gpu="A100-80GB", cpu=8.0, memory=98304, timeout=60 * 90,
              volumes={lib.DATA_MOUNT: data_vol.read_only(), lib.CKPT_MOUNT: ckpt_vol})
def run(tag: str, members: str, lm_dir: str, recipe_id: str, pivot: str = "",
        beam: int = 64, evaluate: bool = True, limit: int = 0, combine: str = "rover",
        reuse: bool = False, blank_variety: bool = False, lid_offsets: str = "",
        env: str = "", out_tag: str = "", lm_swap: str = "", text_voter: str = "") -> dict:
    out = Path(f"{lib.CKPT_MOUNT}/submission_assets/{tag}")
    if not reuse:
        _assemble(out, members, lm_dir, recipe_id, pivot, beam, combine)
    if lid_offsets:
        # text-based variety ID fallback (asr.py `_text_lid`), offsets "azz:0,nhi:-0.3,nhw:-0.3"
        shutil.copy(f"{lib.CKPT_MOUNT}/kenlm_r2/{lm_dir}/nhw_o4.arpa", out / "kenlm" / "nhw_o4.arpa")
        cfg = json.loads((out / "ensemble.json").read_text(encoding="utf-8"))
        cfg["text_lid"] = {"lms": {v: f"{v}_o4.arpa" for v in ("azz", "nhi", "nhw")},
                           "offsets": {k: float(v) for k, v in
                                       (kv.split(":") for kv in lid_offsets.split(","))}}
        (out / "ensemble.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        ckpt_vol.commit()
        lib.log(f"[assets] text_lid {cfg['text_lid']}")
    if text_voter:
        # "name=<volume path of a CT2 dir>:<position>[;name2=...:pos2]" -> assets/t_<name>,
        # cfg["text_voters"] (positions index the hypothesis list; -1 = append at the end)
        voters = []
        for spec in filter(None, text_voter.split(";")):
            name, rest = spec.split("=", 1)
            src, pos = rest.rsplit(":", 1)
            dst = out / f"t_{name}"
            if not dst.exists():
                shutil.copytree(f"{lib.CKPT_MOUNT}/{src}", dst)
            voters.append({"name": name, "dir": f"t_{name}", "position": int(pos), "source": src})
        cfg = json.loads((out / "ensemble.json").read_text(encoding="utf-8"))
        cfg["text_voters"] = voters
        (out / "ensemble.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        ckpt_vol.commit()
        lib.log(f"[assets] text voter {cfg['text_voters']}")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e9
    if not evaluate:
        return {"assets": str(out), "gb": round(size, 2)}
    import os

    for kv in filter(None, env.split(",")):
        k, v = kv.split("=", 1)
        os.environ[k] = v
    if reuse and lm_swap:
        # same members (symlinked), LMs from another kenlm_r2 dir -> /tmp asset view
        view = Path("/tmp/assets_view")
        view.mkdir(parents=True, exist_ok=True)
        for p in out.iterdir():
            if p.name.startswith(("m_", "t_")):
                os.symlink(p, view / p.name)
        shutil.copy(out / "ensemble.json", view / "ensemble.json")
        shutil.copytree(f"{lib.CKPT_MOUNT}/kenlm_r2/{lm_swap}", view / "kenlm")
        lib.log(f"[assets] LM swap -> {lm_swap}")
        return _evaluate(view, out_tag or tag, recipe_id, limit, size, blank_variety,
                         csv_dir=out.parent)
    return _evaluate(out, out_tag or tag, recipe_id, limit, size, blank_variety)


def _assemble(out: Path, members: str, lm_dir: str, recipe_id: str, pivot: str, beam: int,
              combine: str) -> None:
    if out.exists():
        shutil.rmtree(out)
    (out / "kenlm").mkdir(parents=True)
    # output symbols our targets can contain (+ blank/pad/eos/unk/space), from the recipe
    chars = set()
    for r in lib.read_jsonl(Path(lib.DERIVED_ROOT) / recipe_id / "train.jsonl"):
        chars.update(lib.normalize_text(lib.clean_text(r["text"])))

    def keep_for(mdir: Path) -> list[int]:
        labels = json.loads((mdir / "labels.json").read_text(encoding="utf-8"))
        return [i for i, lab in enumerate(labels) if i <= 4 or (lab and lab in chars)]

    spec = []
    for item in members.split(","):
        name, rest = item.split("=")
        export, alpha = rest.rsplit(":", 1)
        mdir = out / f"m_{name}"
        if export.startswith("w2vbert@"):
            # w2vbert@<run_id>[@best] -> omniasr_runs/<run>/hf_avg (or hf_best) + labels + FE
            parts = export.split("@")
            run_dir = Path(f"{lib.CKPT_MOUNT}/omniasr_runs/{parts[1]}")
            shutil.copytree(run_dir / ("hf_best" if len(parts) > 2 else "hf_avg"), mdir)
            shutil.copy(run_dir / "labels.json", mdir / "labels.json")
            from transformers import SeamlessM4TFeatureExtractor

            SeamlessM4TFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0").save_pretrained(mdir)
            kind = "w2vbert"
        else:
            shutil.copytree(Path(f"{lib.CKPT_MOUNT}/hf_exports/{export}"), mdir)
            kind = "omni"
        spec.append({"name": name, "dir": f"m_{name}", "alpha": float(alpha), "beta": 0.0,
                     "kind": kind, "keep_ids": keep_for(mdir), "export": export})
    for f in set(LM_MAP.values()):
        shutil.copy(f"{lib.CKPT_MOUNT}/kenlm_r2/{lm_dir}/{f}", out / "kenlm" / f)
    keep = spec[0]["keep_ids"]
    cfg = {"members": [{k: v for k, v in m.items() if k != "export"} for m in spec],
           "pivot": pivot or spec[0]["name"], "beam": beam, "keep_ids": keep, "combine": combine,
           "lm_by_variety": LM_MAP, "provenance": {"members": spec, "lm_dir": lm_dir,
                                                   "recipe_id": recipe_id}}
    (out / "ensemble.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    ckpt_vol.commit()
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e9
    lib.log(f"[assets] {out}: {len(spec)} members, {len(keep)} kept labels, {size:.2f} GB")


def _evaluate(out: Path, tag: str, recipe_id: str, limit: int, size: float,
              blank_variety: bool = False, csv_dir: Path | None = None) -> dict:
    import os
    import sys

    os.environ["LIT_ASSETS"] = str(out)
    sys.path.insert(0, "/sub")
    import asr  # the submission module, unmodified

    t0 = time.monotonic()
    model = asr.load_transcriber()
    load_s = time.monotonic() - t0
    lib.log(f"[load] {model.name} in {load_s:.1f}s")
    if os.environ.get("LIT_VOTER_POSITION") and getattr(model, "text_voters", None):
        for tv in model.text_voters:
            tv["position"] = int(os.environ["LIT_VOTER_POSITION"])
    val_rows = lib.read_jsonl(Path(lib.DERIVED_ROOT) / recipe_id / "val.jsonl")
    if limit:
        val_rows = val_rows[:limit]
    if os.environ.get("LIT_EVAL_MIN_S"):
        # only clips longer than this (e.g. to test a long-clip-only change); merge the
        # resulting CSV with a full run for the rest
        val_rows = [r for r in val_rows if r["duration"] > float(os.environ["LIT_EVAL_MIN_S"])]
    hyps, t1 = [], time.monotonic()
    for row in val_rows:
        hyps.append(model.transcribe(Path(lib.DEV_CLIPS) / row["id"], language="" if blank_variety else row["variety"]))
    secs = time.monotonic() - t1
    b = lib.wer_breakdown(val_rows, hyps)
    rew = lib.reweighted_wer(b)["reweighted_wer"]
    lib.log(f"[real-path] reweighted {rew:.4f} " + lib.format_breakdown(b).strip())
    per_clip = secs / len(val_rows)
    lib.log(f"[timing] {per_clip:.2f} s/clip -> 1235 test clips ~ {per_clip * 1235 / 60:.1f} min "
            f"(+ load {load_s:.0f}s)")
    import pandas as pd

    pd.DataFrame({"id": [r["id"] for r in val_rows], "variety": [r["variety"] for r in val_rows],
                  "reference": [r["text"] for r in val_rows], "hypothesis": hyps}).to_csv(
        (csv_dir or out.parent) / f"{tag}{'_blank' if blank_variety else ''}_realpath.csv", index=False)
    ckpt_vol.commit()
    return {"reweighted": rew, "by_variety": {k: v["wer"] for k, v in b["by_variety"].items()},
            "s_per_clip": per_clip, "load_s": load_s, "gb": round(size, 2)}


@app.local_entrypoint()
def main(tag: str, members: str, lm_dir: str, recipe_id: str, pivot: str = "",
         no_eval: bool = False, limit: int = 0, combine: str = "rover",
         reuse: bool = False, blank_variety: bool = False, lid_offsets: str = "",
         env: str = "", out_tag: str = "", lm_swap: str = "", text_voter: str = "") -> None:
    print(json.dumps(run.remote(tag=tag, members=members, lm_dir=lm_dir, recipe_id=recipe_id,
                                pivot=pivot, evaluate=not no_eval, limit=limit,
                                combine=combine, reuse=reuse,
                                blank_variety=blank_variety, lid_offsets=lid_offsets,
                                env=env, out_tag=out_tag, lm_swap=lm_swap,
                                text_voter=text_voter),
                     indent=1))
