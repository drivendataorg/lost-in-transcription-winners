"""pyctcdecode + KenLM decoding of held-out CTC log-probs, alpha sweeps, per-variety LMs.

Source: competition code, originally `src/lm/decode_ctc_lm.py`; logic unchanged (comments scrubbed, paths adapted to this archive).

KenLM + pyctcdecode decoding for round-2 omniASR CTC checkpoints (v2 written tokenizer).

Three steps, all leak-free by construction (LM text = the recipe's train.jsonl only):
  1. build_lms   (CPU)  word-level KenLM ARPAs from the recipe's train text, in the exact
                        target form the CTC model is trained on (score.py normalize_text):
                        one LM over all varieties + one per scored variety (azz/nhi/nhw).
                        The test manifest has a `language` column, so a per-variety LM is
                        selectable at inference.
  2. dump_logits (GPU)  log-probs of a run's best.pt on dev-val -> npz (float16).
  3. decode_grid (CPU)  greedy vs beam+LM over an (lm, alpha, beta) grid, per variety.
                        NOTE: alpha/beta are chosen on dev-val (2-3 scalars; mild selection
                        bias, reported as such).

    modal run src/lm/decode_ctc_lm.py::build_lms --recipe-id recipe_dc9e93b4
    modal run src/lm/decode_ctc_lm.py::dump_logits --run-id <run>
    modal run src/lm/decode_ctc_lm.py::decode_grid --run-id <run> --recipe-id recipe_dc9e93b4
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

import pipeline_lib as lib

app = modal.App("nahuatl-decode-ctc-lm")
data_vol = modal.Volume.from_name(lib.DATA_VOLUME)
ckpt_vol = modal.Volume.from_name(lib.CKPT_VOLUME)

RUNS_ROOT = f"{lib.CKPT_MOUNT}/omniasr_runs"
LM_ROOT = f"{lib.CKPT_MOUNT}/kenlm_r2"
FAIRSEQ2_HOME = f"{lib.CKPT_MOUNT}/fairseq2_home"

lm_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("build-essential", "cmake", "libboost-all-dev", "libeigen3-dev",
                 "zlib1g-dev", "curl")
    .run_commands(
        "cd /tmp && curl -L -o kenlm.tar.gz https://kheafield.com/code/kenlm.tar.gz && "
        "tar -xzf kenlm.tar.gz && cd kenlm && mkdir build && cd build && "
        "cmake .. -DKENLM_MAX_ORDER=10 && make -j8 lmplz build_binary && "
        "cp bin/lmplz bin/build_binary /usr/local/bin/"
    )
    .pip_install("numpy<2.3", "cython>=3.0.0")
    .pip_install("kenlm", "pyctcdecode", "jiwer", "pandas<2.3")
    .add_local_python_source("pipeline_lib")
)

gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libsndfile1", "ffmpeg")
    .pip_install("omnilingual-asr==0.2.0", "torch==2.8.0", "torchaudio==2.8.0",
                 "soundfile", "librosa", "numpy", "pandas", "jiwer")
    .add_local_python_source("pipeline_lib", "train_omniasr_ctc")
)


def _target(text: str, lowercase: bool) -> str:
    import re

    t = lib.normalize_text(lib.clean_text(text))
    t = t.lower() if lowercase else t
    return re.sub(r"\s+", " ", t).strip()


@app.function(image=lm_image, cpu=8.0, memory=32768, timeout=60 * 60,
              volumes={lib.DATA_MOUNT: data_vol.read_only(), lib.CKPT_MOUNT: ckpt_vol})
def build_lms(recipe_id: str, order: int = 4, lowercase: bool = False,
              prune: str = "0 0 1", extra_text: str = "", tag: str = "",
              dev_weight: int = 1, daily_expr_repeat: int = 0, ud_azz_repeat: int = 0) -> dict:
    """extra_text: comma list of EXTRA_SOURCES whose FULL transcript set (not just the hours
    capped into the recipe) is added as LM text - still no dev text, so still leak-free."""
    import subprocess

    rows = lib.read_jsonl(Path(lib.DERIVED_ROOT) / recipe_id / "train.jsonl")
    for name in [n for n in extra_text.split(",") if n]:
        more, stats = lib.load_amith_cv_rows(name, 1e9)
        lib.log(f"[lm] +{name}: {stats}")
        rows += more
    if daily_expr_repeat:
        # Kaltepetlahtol "Daily Expressions" (azz, CC-BY-SA-4.0; used with the dataset owner's written permission): 1,077
        # sentences / 3.7k tokens in the dev-azz dialect (covers 60.5 % of dev-train azz
        # tokens incl. `xe`, `liuis` that the 1.4 M-token OpenSLR text lacks). Already in
        # the competition k/s/u/j convention -> only the scorer normalizer is applied.
        import csv

        path = Path(lib.DATA_MOUNT) / "pugh_daily_expr" / "daily_expressions_highland_puebla_nahuatl.tsv"
        with path.open(encoding="utf-8", newline="") as fh:
            daily = [r["azz"] for r in csv.DictReader(fh, delimiter="\t") if r.get("azz", "").strip()]
        for text in daily:
            rows += [{"text": text, "variety": "azz", "source": "daily_expr"}] * daily_expr_repeat
        lib.log(f"[lm] +daily_expr: {len(daily)} sentences x{daily_expr_repeat}")
    if ud_azz_repeat:
        # UD_Highland_Puebla_Nahuatl-ITML (CC-BY-SA-4.0) sentence text, w->u and saltillo
        # h->j mapped locally (fingerprint matches dev); 1,260 sentences / 7,951 words.
        ud = (Path(lib.DATA_MOUNT) / "ud_treebanks" / "azz_ud_mapped.txt").read_text(
            encoding="utf-8").splitlines()
        for text in [t for t in ud if t.strip()]:
            rows += [{"text": text, "variety": "azz", "source": "daily_expr"}] * ud_azz_repeat
        lib.log(f"[lm] +ud_azz: {len(ud)} sentences x{ud_azz_repeat}")
    groups: dict[str, list[str]] = {"all": [], "azz": [], "nhi": [], "nhw": []}
    seen: dict[str, set] = {k: set() for k in groups}
    for row in rows:
        text = _target(row["text"], lowercase)
        if not text:
            continue
        # dev_weight > 1: repeat dev-TRAIN sentences (WhatsApp register, exact test
        # spelling) so the LM is not swamped by 147k OpenSLR field-recording sentences.
        # Dev-val never reaches train.jsonl, so this stays leak-free.
        reps = dev_weight if row.get("source") == "dev" else 1
        if row.get("source") == "daily_expr":  # repeated rows arrive pre-duplicated
            for key in ("all", "azz"):
                groups[key].append(text)
            continue
        for key in ("all", row.get("variety", "")):
            if key in groups and text not in seen[key]:
                seen[key].add(text)
                groups[key].extend([text] * reps)
    out = Path(LM_ROOT) / (recipe_id + (f"_{tag}" if tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for key, lines in groups.items():
        if not lines:
            continue
        corpus = Path("/tmp") / f"{key}.txt"
        corpus.write_text("\n".join(lines) + "\n", encoding="utf-8")
        arpa = out / f"{key}_o{order}.arpa"
        cmd = ["lmplz", "-o", str(order), "--discount_fallback", "-S", "40%"]
        if prune:
            cmd += ["--prune", *prune.split()[: order]]
        with corpus.open("rb") as fin, arpa.open("wb") as fout:
            res = subprocess.run(cmd, stdin=fin, stdout=fout, stderr=subprocess.PIPE)
        if res.returncode != 0:
            raise RuntimeError(res.stderr.decode()[-2000:])
        words = sum(len(l.split()) for l in lines)
        report[key] = {"sentences": len(lines), "words": words,
                       "arpa_mb": round(arpa.stat().st_size / 1e6, 1)}
        lib.log(f"[lm] {key}: {report[key]}")
    lib.write_json(out / "lm_report.json", report)
    ckpt_vol.commit()
    return report


@app.function(image=gpu_image, gpu="H100", cpu=8.0, memory=65536, timeout=60 * 60,
              volumes={lib.DATA_MOUNT: data_vol.read_only(), lib.CKPT_MOUNT: ckpt_vol})
def dump_logits(run_id: str, checkpoint: str = "best.pt", out_name: str = "val_logprobs.npz") -> dict:
    import os

    import numpy as np
    import torch

    Path(FAIRSEQ2_HOME).mkdir(parents=True, exist_ok=True)
    os.environ["HOME"] = FAIRSEQ2_HOME
    from fairseq2.models.hub import load_model
    from fairseq2.nn import BatchLayout

    import train_omniasr_ctc as T

    run_dir = Path(RUNS_ROOT) / run_id
    config = json.loads((run_dir / "config.json").read_text())
    val_rows = lib.read_jsonl(Path(lib.DERIVED_ROOT) / config["recipe_id"] / "val.jsonl")
    tokenizer, _ = T.load_tokenizer_named(config["tokenizer_name"])
    model = load_model(config["model_card"], dtype=torch.float32, device=torch.device("cuda"))
    state = torch.load(run_dir / checkpoint, map_location="cuda")
    model.load_state_dict(state)
    model.eval()
    decoder = tokenizer.create_decoder()
    labels = []
    for i in range(tokenizer.vocab_info.size):
        try:
            s = decoder(torch.tensor([i]))
            labels.append(s if isinstance(s, str) else str(s))
        except Exception:  # noqa: BLE001
            labels.append("")
    arrays = {}
    with torch.no_grad():
        for row in val_rows:
            audio = T.normalize_waveform(lib.load_wav16(row["audio"]))
            source = torch.from_numpy(audio)[None].cuda()
            layout = BatchLayout.of(source, seq_lens=[len(audio)])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, out_layout = model(source, layout)
            lp = torch.log_softmax(logits.float(), dim=-1)[0, : int(out_layout.seq_lens[0])]
            arrays[row["id"]] = lp.cpu().numpy().astype(np.float16)
    np.savez_compressed(run_dir / out_name, **arrays)
    (run_dir / "labels.json").write_text(json.dumps(labels, ensure_ascii=False), encoding="utf-8")
    ckpt_vol.commit()
    return {"clips": len(arrays), "labels": len(labels), "sample_labels": labels[:12]}


@app.function(image=lm_image, cpu=8.0, memory=16384, timeout=60 * 90,
              volumes={lib.CKPT_MOUNT: ckpt_vol})
def fetch_asset(url: str, cache_hash: str, parts: int = 32) -> dict:
    """Parallel HTTP-Range download of a fairseq2 asset straight into its cache slot
    (<FAIRSEQ2_HOME>/.cache/fairseq2/assets/<hash>/<filename>). dl.fbaipublicfiles.com gave a
    single connection 0.8-4 MB/s for the 11.5 GB CTC-3B-v2 checkpoint (~4 h)."""
    import os
    import time
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    req = urllib.request.Request(url, method="HEAD")
    size = int(urllib.request.urlopen(req, timeout=60).headers["Content-Length"])
    dest_dir = Path(FAIRSEQ2_HOME) / ".cache/fairseq2/assets" / cache_hash
    dest_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path("/tmp") / url.rsplit("/", 1)[-1]
    with tmp.open("wb") as fh:
        fh.truncate(size)
    chunk = 64 << 20
    ranges = [(o, min(o + chunk, size) - 1) for o in range(0, size, chunk)]
    t0 = time.monotonic()

    def get(rng):
        lo, hi = rng
        for attempt in range(8):
            try:
                r = urllib.request.Request(url, headers={"Range": f"bytes={lo}-{hi}"})
                data = urllib.request.urlopen(r, timeout=300).read()
                if len(data) != hi - lo + 1:
                    raise IOError("short read")
                fd = os.open(tmp, os.O_WRONLY)
                os.pwrite(fd, data, lo)
                os.close(fd)
                return len(data)
            except Exception:  # noqa: BLE001
                time.sleep(2 ** attempt)
        raise IOError(f"range {lo}-{hi} failed")

    done = 0
    with ThreadPoolExecutor(parts) as pool:
        for n in pool.map(get, ranges):
            done += n
    secs = time.monotonic() - t0
    lib.log(f"[fetch] {size / 1e9:.2f} GB in {secs:.0f}s ({size / 1e6 / secs:.0f} MB/s)")
    import shutil

    shutil.copyfile(tmp, dest_dir / tmp.name)
    ckpt_vol.commit()
    return {"bytes": size, "seconds": round(secs), "dest": str(dest_dir / tmp.name)}


@app.function(image=gpu_image, cpu=8.0, memory=65536, timeout=60 * 30,
              volumes={lib.CKPT_MOUNT: ckpt_vol})
def describe_model(model_card: str = "omniASR_CTC_1B_v2") -> str:
    """Module tree + state-dict keys/shapes, to write a fairseq2-free forward pass."""
    import os

    import torch

    Path(FAIRSEQ2_HOME).mkdir(parents=True, exist_ok=True)
    os.environ["HOME"] = FAIRSEQ2_HOME
    from fairseq2.models.hub import load_model

    model = load_model(model_card, dtype=torch.float32, device=torch.device("cpu"))
    lines = [repr(model)[:20000], "", "STATE DICT:"]
    for k, v in model.state_dict().items():
        if ".layers." in k and not (".layers.0." in k):
            continue
        lines.append(f"{k} {tuple(v.shape)} {v.dtype}")
    text = "\n".join(lines)
    out = Path(f"{lib.CKPT_MOUNT}/model_desc_{model_card}.txt")
    out.write_text(text)
    ckpt_vol.commit()
    return text


@app.function(image=lm_image, cpu=4.0, memory=32768, timeout=60 * 20,
              volumes={lib.DATA_MOUNT: data_vol.read_only(), lib.CKPT_MOUNT: ckpt_vol})
def lm_probe(lm_a: str, lm_b: str, recipe_id: str = "recipe_51b4b431", n: int = 8) -> dict:
    """Do two LM dirs actually score dev-train sentences differently? (sanity check after
    the dev-weighted LM decoded byte-identically to the unweighted one)."""
    import kenlm

    rows = [r for r in lib.read_jsonl(Path(lib.DERIVED_ROOT) / recipe_id / "train.jsonl")
            if r.get("source") == "dev"][:: 97][:n]
    out = {}
    for name in ("all_o4.arpa", "azz_o4.arpa"):
        ma = kenlm.Model(str(Path(LM_ROOT) / lm_a / name))
        mb = kenlm.Model(str(Path(LM_ROOT) / lm_b / name))
        out[name] = [(r["text"][:50], round(ma.score(_target(r["text"], False)), 2),
                      round(mb.score(_target(r["text"], False)), 2)) for r in rows]
        lib.log(f"[probe] {name}: {out[name]}")
    return out


@app.function(image=lm_image, cpu=4.0, memory=32768, timeout=60 * 20,
              volumes={lib.DATA_MOUNT: data_vol.read_only(), lib.CKPT_MOUNT: ckpt_vol})
def decode_probe(run_id: str, lm_a: str, lm_b: str, n: int = 12) -> dict:
    """Same log-probs, decoded with: no LM, LM a, LM b, and LM a with alpha 0 -> are the
    hypotheses actually LM-dependent?"""
    import numpy as np
    from pyctcdecode import build_ctcdecoder

    run_dir = Path(RUNS_ROOT) / run_id
    label_path = next(Path(f"{lib.CKPT_MOUNT}/hf_exports").glob("*/labels.json"))
    labels = json.loads(label_path.read_text(encoding="utf-8"))
    labels[0] = ""
    for i in (1, 2, 3):
        labels[i] = f"\ufffe<{i}>"
    labels[4] = " "
    seen = set()
    for i, lab in enumerate(labels):
        if lab in seen and i > 4:
            labels[i] = f"\ufffe<dup{i}>"
        seen.add(labels[i])
    multi = sum(1 for l in labels if len(l) > 1 and not l.startswith("\ufffe"))
    lib.log(f"[probe] labels: {len(labels)}, multi-char labels: {multi}, sample {labels[4:40]}")
    val_rows = [r for r in lib.read_jsonl(Path(lib.DERIVED_ROOT) / "recipe_dc9e93b4" / "val.jsonl")
                if r["variety"] == "azz"][:n]
    logp = np.load(run_dir / "val_logprobs.npz")
    decs = {
        "nolm": build_ctcdecoder(labels),
        "A": build_ctcdecoder(labels, kenlm_model_path=str(Path(LM_ROOT) / lm_a / "all_o4.arpa"), alpha=0.7, beta=0.0),
        "B": build_ctcdecoder(labels, kenlm_model_path=str(Path(LM_ROOT) / lm_b / "all_o4.arpa"), alpha=0.7, beta=0.0),
        "A_a0": build_ctcdecoder(labels, kenlm_model_path=str(Path(LM_ROOT) / lm_a / "all_o4.arpa"), alpha=0.0, beta=0.0),
        "A_a3": build_ctcdecoder(labels, kenlm_model_path=str(Path(LM_ROOT) / lm_a / "all_o4.arpa"), alpha=3.0, beta=0.0),
    }
    out = []
    for r in val_rows:
        lp = np.asarray(logp[r["id"]], dtype=np.float32)
        hyp = {k: d.decode(lp, beam_width=64) for k, d in decs.items()}
        out.append({"ref": r["text"], **hyp})
        lib.log(f"[probe] REF {r['text'][:90]}")
        for k, v in hyp.items():
            lib.log(f"[probe]  {k:5s} {v[:90]}")
    diff = {k: sum(o[k] != o["nolm"] for o in out) for k in decs}
    lib.log(f"[probe] clips differing from no-LM: {diff}")
    return diff


def _decode_one(args):
    """Worker: one (lm, alpha, beta) config over all clips -> hypotheses."""
    import numpy as np
    from pyctcdecode import build_ctcdecoder

    lm_paths, alpha, beta, beam, labels, items, temp, tmin, bprune = args
    decoders = {}
    hyps = {}
    for clip_id, variety, lp in items:
        key = lm_paths.get(variety, lm_paths.get("all"))
        if key not in decoders:
            decoders[key] = build_ctcdecoder(labels, kenlm_model_path=key, alpha=alpha, beta=beta)
        x = np.asarray(lp, dtype=np.float32)
        if temp != 1.0:  # soften peaked CTC posteriors so LM alternatives survive pruning
            x = x / temp
            x = x - np.log(np.exp(x).sum(-1, keepdims=True))
        hyps[clip_id] = decoders[key].decode(x, beam_width=beam, token_min_logp=tmin,
                                             beam_prune_logp=bprune)
    return (alpha, beta, tuple(sorted(lm_paths.items())), temp, tmin), hyps


@app.function(image=lm_image, cpu=32.0, memory=65536, timeout=60 * 60 * 2,
              volumes={lib.DATA_MOUNT: data_vol.read_only(), lib.CKPT_MOUNT: ckpt_vol})
def decode_grid(run_id: str, lm_recipe_id: str, order: int = 4, beam: int = 64,
                alphas: str = "0.3,0.5,0.7,0.9", betas: str = "0.0,1.0,2.0",
                lm_set: str = "grid", logits_file: str = "val_logprobs.npz",
                extra_runs: str = "", out_tag: str = "", temps: str = "1.0",
                token_min_logp: float = -5.0, beam_prune_logp: float = -10.0,
                ens_mode: str = "prob", restrict_vocab: bool = False) -> dict:
    import re
    from multiprocessing import Pool

    import numpy as np

    run_dir = Path(RUNS_ROOT) / run_id
    config = json.loads((run_dir / "config.json").read_text())
    val_rows = lib.read_jsonl(Path(lib.DERIVED_ROOT) / config["recipe_id"] / "val.jsonl")
    label_path = run_dir / "labels.json"
    if not label_path.exists():  # same written_v2 tokenizer for every v2 run
        label_path = next(Path(f"{lib.CKPT_MOUNT}/hf_exports").glob("*/labels.json"))
    labels = json.loads(label_path.read_text(encoding="utf-8"))
    # pyctcdecode: blank = "", word delimiter = " ", unique placeholders for other specials
    labels = list(labels)
    labels[0] = ""
    for i in (1, 2, 3):
        labels[i] = f"\ufffe<{i}>"
    labels[4] = " "
    seen = set()
    for i, lab in enumerate(labels):  # pyctcdecode rejects duplicates
        if lab in seen and i > 4:
            labels[i] = f"\ufffe<dup{i}>"
        seen.add(labels[i])
    logp = np.load(run_dir / logits_file)
    # Frame-level ensemble: every v2 CTC card shares the written_v2 vocabulary and the same
    # conv front-end (20 ms frames), so log-probs of several runs can be averaged per frame
    # before LM decoding (typically stronger than word-level ROVER).
    others = [np.load(Path(RUNS_ROOT) / r / logits_file) for r in extra_runs.split(",") if r]

    def combined(clip_id):
        arrays = [logp[clip_id].astype(np.float32)] + [o[clip_id].astype(np.float32) for o in others]
        n = min(len(a) for a in arrays)
        stack = np.stack([a[:n] for a in arrays])
        if ens_mode == "logmean":
            mean = stack.mean(0)
            # renormalize so each frame is a proper log-distribution again
            return mean - np.log(np.exp(mean).sum(-1, keepdims=True))
        # "prob": arithmetic mean of probabilities. Peaky CTC models put their spikes on
        # slightly different frames; a geometric (log) mean multiplies a spike by the
        # other model's ~0 probability and wipes it out (measured: log-mean ensembles of
        # E1..E4 decoded at 0.77-0.91 WER).
        m = stack.max(0)
        return m + np.log(np.exp(stack - m).mean(0))

    items = [(r["id"], r["variety"], combined(r["id"]) if others else logp[r["id"]])
             for r in val_rows]
    if restrict_vocab:
        # Keep only the output symbols our targets can contain (+ blank/pad/eos/unk/space)
        # and renormalize: ~80 instead of 10,288 columns -> pyctcdecode is far faster and
        # can no longer emit CJK/Cyrillic junk. Must be checked not to cost WER.
        train_rows = lib.read_jsonl(Path(lib.DERIVED_ROOT) / config["recipe_id"] / "train.jsonl")
        chars = set("".join(_target(r["text"], False) for r in train_rows))
        keep = [i for i, lab in enumerate(labels) if i <= 4 or lab in chars]
        lib.log(f"[restrict] {len(keep)} of {len(labels)} labels kept")
        labels = [labels[i] for i in keep]
        idx = np.array(keep)

        def cut(lp):
            x = np.asarray(lp, dtype=np.float32)[:, idx]
            return x - np.log(np.exp(x).sum(-1, keepdims=True))

        items = [(a, b, cut(c)) for a, b, c in items]
    if others:
        mism = sum(1 for r in val_rows if len({len(logp[r["id"]])} | {len(o[r["id"]]) for o in others}) > 1)
        first = val_rows[0]["id"]
        agree = [float((logp[first].argmax(-1) == o[first].argmax(-1)).mean()) for o in others]
        lib.log(f"[ensemble] {ens_mode}-averaging {1 + len(others)} runs; clips with frame-count "
                f"mismatch: {mism}; clip0 argmax agreement vs pivot: {[round(a, 3) for a in agree]}")

    def clean(text: str) -> str:
        text = re.sub("\ufffe<[^>]*>", "", text).replace("\u2047", " ")
        return re.sub(r"\s+", " ", text).strip()

    def score(hyps: dict) -> dict:
        hyp_list = [clean(hyps[r["id"]]) for r in val_rows]
        b = lib.wer_breakdown(val_rows, hyp_list)
        return {"reweighted": lib.reweighted_wer(b)["reweighted_wer"],
                "by_variety": {k: round(v["wer"], 4) for k, v in b["by_variety"].items()}}

    # greedy baseline from the same log-probs
    greedy = {}
    for clip_id, _, lp in items:
        ids = np.asarray(lp).argmax(-1)
        out, prev = [], None
        for t in ids:
            if t != prev and t > 3:
                out.append(labels[t])
            prev = t
        greedy[clip_id] = "".join(out)
    results = {"greedy": score(greedy)}
    lib.log(f"[greedy] {results['greedy']}")

    lm_dir = Path(LM_ROOT) / lm_recipe_id
    lm_all = {"all": str(lm_dir / f"all_o{order}.arpa")}
    lm_var = {**lm_all, **{v: str(lm_dir / f"{v}_o{order}.arpa") for v in ("azz", "nhi", "nhw")
                            if (lm_dir / f"{v}_o{order}.arpa").exists()}}
    # nhw's own LM is tiny (87k words) and hurt on E1 -> mixed: per-variety for azz/nhi only
    lm_mix = {k: v for k, v in lm_var.items() if k != "nhw"}
    jobs = []
    lm_sets = {"all": (lm_all,), "var": (lm_var,), "mix": (lm_mix,),
               "grid": (lm_all, lm_var, lm_mix)}[lm_set]
    for lm_paths in lm_sets:
        for a in (float(x) for x in alphas.split(",")):
            for b in (float(x) for x in betas.split(",")):
                for tp in (float(x) for x in temps.split(",")):
                    jobs.append((lm_paths, a, b, beam, labels, items, tp, token_min_logp,
                                 beam_prune_logp))
    lib.log(f"[grid] {len(jobs)} configs x {len(items)} clips")
    best = None
    best_hyps = None
    with Pool(min(32, len(jobs))) as pool:
        for key, hyps in pool.imap_unordered(_decode_one, jobs):
            s = score(hyps)
            lm_keys = {k for k, _ in key[2]}
            label = ("per-variety" if "nhw" in lm_keys else "mix(azz,nhi)"
                     if len(lm_keys) > 1 else "all")
            name = f"{label} a={key[0]} b={key[1]} T={key[3]} tmin={key[4]}"
            results[name] = s
            lib.log(f"[grid] {name}: {s}")
            if best is None or s["reweighted"] < results[best]["reweighted"]:
                best, best_hyps = name, hyps
    import pandas as pd

    pd.DataFrame({"id": [r["id"] for r in val_rows],
                  "variety": [r["variety"] for r in val_rows],
                  "reference": [r["text"] for r in val_rows],
                  "hypothesis": [clean(best_hyps[r["id"]]) for r in val_rows],
                  "greedy": [clean(greedy[r["id"]]) for r in val_rows]}).to_csv(
        run_dir / f"lm_best_{lm_recipe_id}{out_tag}.csv", index=False)
    results["best"] = best
    lib.log(f"[best] {best}: {results[best]}  vs greedy {results['greedy']}")
    (run_dir / f"lm_grid_{lm_recipe_id}{out_tag}.json").write_text(json.dumps(results, indent=1))
    ckpt_vol.commit()
    return {"greedy": results["greedy"], "best": best, "best_score": results[best]}
