#!/usr/bin/env python3
"""Decode dev clips (or Miami segments) with faster-whisper's batched pipeline; writes JSONL hyps (local GPU).

    uv run --with faster-whisper==1.2.1 --with ctranslate2==4.8.2 python scripts/eval_fw_spen.py \
        --model artifacts/whisper_ft/ft_f1/ct2 --fold 1 --variants es_p2,auto_p2,es_noprompt --out-dir artifacts/whisper_ft/ft_f1
    ... --miami-filter --model models/base/fw-large-v3-turbo --out data/interim/miami16k_filter_turbo.csv

Dev mode writes <out-dir>/hyps_<variant>.jsonl (score with scripts/score_hyps_spen.py). Filter mode decodes every
Miami segment (beam 1, prompt PROMPT2) and writes seg_id,errors,words (case-insensitive, official normaliser).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))  # lit_nah lives next to this script
from lit_nah.textnorm import official_normalize  # noqa: E402

PROMPT = "Okay, so, uh, mañana vamos a la tienda, ¿sí? And then, um, we can go a comer algo, you know."
PROMPT2 = ("Eh, pues, I don't know, este, creo que sí. Um, did you call a tu mamá? Ya, ya le dije que we'll be there "
           "a las seis, okay?")
PROMPT3 = "Sí, y luego, uh, I was like, no sé, este... it's fine. ¿Y tú qué vas a hacer? Okay, bye."
VARIANTS = {"es_p2": dict(language="es", initial_prompt=PROMPT2), "auto_p2": dict(language=None, initial_prompt=PROMPT2),
            "es_noprompt": dict(language="es"), "auto_noprompt": dict(language=None),
            "auto_p1": dict(language=None, initial_prompt=PROMPT), "en_p2": dict(language="en", initial_prompt=PROMPT2),
            "auto_p3": dict(language=None, initial_prompt=PROMPT3)}
DEV = ROOT / "data/raw/enspa_dev"


def lev(r, h):
    prev = list(range(len(h) + 1))
    for i, x in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, y in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def seg_scores(segs) -> dict:
    """Per-clip decode scores kept next to each hypothesis (for a later per-clip selector between systems). They are
    model-specific, not probabilities comparable across models: calibrate before combining."""
    segs = list(segs)
    dur = [max(1e-3, s.end - s.start) for s in segs]
    return {"hyp": " ".join(s.text.strip() for s in segs).strip(), "n_seg": len(segs),
            "avg_logprob": round(sum(s.avg_logprob * d for s, d in zip(segs, dur)) / sum(dur), 4) if segs else None,
            "max_no_speech_prob": round(max(s.no_speech_prob for s in segs), 4) if segs else None,
            "max_compression_ratio": round(max(s.compression_ratio for s in segs), 3) if segs else None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--fold", default="", help="dev fold to decode ('' = all dev)")
    ap.add_argument("--variants", default="es_p2,auto_p2,es_noprompt")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--miami-filter", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "data/interim/miami16k_filter.csv"))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--dev-dir", default=str(DEV))
    ap.add_argument("--folds", default=str(ROOT / "configs/folds_comp_dev_spen.csv"))
    ap.add_argument("--segments", default=str(ROOT / "data/processed/miami_segments.csv"))
    ap.add_argument("--seg-dir", default=str(ROOT / "data/interim/miami16k"))
    ap.add_argument("--time-limit", type=float, default=0, help="stop the Miami filter after N seconds (resumable)")
    ap.add_argument("--eval-segments", default="", help="CSV (seg_id,convo_id,...,text) to decode instead of dev; name:path pairs, comma-separated")
    a = ap.parse_args(argv)
    dev = Path(a.dev_dir)

    import os

    if os.name == "nt":  # CT2 on Windows needs cublas64_12.dll: run with `--with nvidia-cublas-cu12`
        import importlib.util

        spec = importlib.util.find_spec("nvidia")
        for base in (list(spec.submodule_search_locations) if spec else []):
            for sub in ("cublas", "cuda_runtime", "cudnn"):
                d = Path(base) / sub / "bin"
                if d.exists():
                    os.add_dll_directory(str(d))
                    os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    pipe = BatchedInferencePipeline(WhisperModel(a.model, device="cuda", compute_type="float16"))
    t0 = time.time()
    if a.miami_filter:
        rows = list(csv.DictReader(open(a.segments, encoding="utf-8")))
        seg_dir = Path(a.seg_dir)
        done = {}
        if Path(a.out).exists():
            done = {r["seg_id"]: r for r in csv.DictReader(open(a.out, encoding="utf-8"))}
        f = open(a.out, "a", encoding="utf-8", newline="")
        w = csv.DictWriter(f, fieldnames=["seg_id", "errors", "words"])
        if not done:
            w.writeheader()
        for k, r in enumerate(rows):
            p = seg_dir / f"{r['seg_id']}.flac"
            if r["seg_id"] in done or not p.exists():
                continue
            segs, _ = pipe.transcribe(str(p), beam_size=1, batch_size=16, initial_prompt=PROMPT2)
            hyp = " ".join(s.text.strip() for s in segs)
            rt, ht = official_normalize(r["text"]).lower().split(), official_normalize(hyp).lower().split()
            w.writerow({"seg_id": r["seg_id"], "errors": lev(rt, ht), "words": len(rt)})
            if k % 500 == 0:
                f.flush()
                print(f"{k}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
            if a.time_limit and time.time() - t0 > a.time_limit:
                print(f"time limit reached at {k}/{len(rows)}", flush=True)
                break
        f.close()
        return 0
    if a.eval_segments:  # Miami hold-out / short-clip panels: hyps_<variant>__<name>.jsonl (utt_id = seg_id)
        out = Path(a.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for spec in a.eval_segments.split(","):
            name, path = spec.split(":", 1)
            rows = list(csv.DictReader(open(path, encoding="utf-8")))
            for v in a.variants.split(","):
                t1 = time.time()
                with open(out / f"hyps_{v}__{name}.jsonl", "w", encoding="utf-8") as f:
                    for r in rows:
                        p = Path(a.seg_dir) / f"{r['seg_id']}.flac"
                        if not p.exists():
                            raise FileNotFoundError(f"missing audio for {r['seg_id']} (refusing to score a subset)")
                        segs, _ = pipe.transcribe(str(p), beam_size=a.beam, batch_size=a.batch, task="transcribe", **VARIANTS[v])
                        f.write(json.dumps({"utt_id": r["seg_id"], **seg_scores(segs)}, ensure_ascii=False) + "\n")
                print(f"{name} {v}: {len(rows)} segs in {time.time() - t1:.0f}s", flush=True)
        return 0
    folds = {r["utt_id"]: r["fold"] for r in csv.DictReader(open(a.folds, encoding="utf-8"))}
    meta = list(csv.DictReader(open(dev / "metadata.tsv", encoding="utf-8", newline=""), delimiter="\t", quoting=csv.QUOTE_NONE))
    clips = [m["audio_filename"] for m in meta if not a.fold or folds.get(Path(m["audio_filename"]).stem) == a.fold]
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for v in a.variants.split(","):
        t1 = time.time()
        with open(out / f"hyps_{v}.jsonl", "w", encoding="utf-8") as f:
            for c in clips:
                segs, _ = pipe.transcribe(str(dev / "clips" / c), beam_size=a.beam, batch_size=a.batch, task="transcribe",
                                          **VARIANTS[v])
                f.write(json.dumps({"utt_id": Path(c).stem, **seg_scores(segs)}, ensure_ascii=False) + "\n")
        print(f"{v}: {len(clips)} clips in {time.time() - t1:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
