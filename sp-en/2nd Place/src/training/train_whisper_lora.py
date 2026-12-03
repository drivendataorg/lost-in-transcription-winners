#!/usr/bin/env python3
"""Whisper large-v3 LoRA fine-tuning for SP-EN.

    python src/training/train_whisper_lora.py --run ft_f1 --heldout 1 [--steps 400 --batch 4 --accum 8 ...]

Data: Miami segments (data/processed/miami_segments.csv + data/interim/miami16k/*.flac, optionally filtered by
--filter-csv / --max-wer) + dev clips of the non-held-out speaker fold (x --dev-repeat). Targets are dev-style
verbatim text with the fixed language token (--lang, default es); the bilingual prompt PROMPT2 is placed in the
<|startofprev|> slot on --prompt-frac of the samples (loss-masked). LoRA r/alpha on q/k/v/out/fc1/fc2, label
smoothing, SpecAugment. Optional contrastive near-miss term (--neg-jsonl, arXiv 2606.06985 without the LLM
expansion): per sample with near-miss hypotheses from the model's own N-best, InfoNCE over the length-normalised
sequence log-likelihoods of [reference, near-misses] (beta 1, weight --cl-weight), sharing one encoder pass with the CE
term. --init-adapter continues from an existing adapter (step count and scheduler start at 0). Saves full optimizer/scheduler/scaler/sampler/RNG checkpoints every --save-every steps and a merged fp16 HF model at the end
(artifacts/whisper_ft/<run>/merged). Convert with:
    uv run --with ctranslate2==4.8.2 ct2-transformers-converter --model <merged> --output_dir <ct2> \
        --quantization float16 --copy_files tokenizer.json preprocessor_config.json
Console: counts, losses, timings only.
"""

from __future__ import annotations

import argparse
import csv
import json
import hashlib
import os
import importlib.metadata
import random
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))  # lit_nah lives next to this script
from lit_nah.audio import load_audio  # noqa: E402
from lit_nah.textnorm import official_normalize  # noqa: E402
from lit_nah.losses import label_smoothed_cross_entropy

PROMPT2 = ("Eh, pues, I don't know, este, creo que sí. Um, did you call a tu mamá? Ya, ya le dije que we'll be there "
           "a las seis, okay?")
DEV = ROOT / "data/raw/enspa_dev"


def read_csv(p, delim=","):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter=delim, quoting=csv.QUOTE_NONE if delim == "\t" else csv.QUOTE_MINIMAL))


class DS(torch.utils.data.Dataset):
    def __init__(self, items, proc, tok, prompt_ids, prompt_frac, specaug, negs=None):
        self.items, self.proc, self.tok = items, proc, tok
        self.prompt_ids, self.prompt_frac, self.specaug = prompt_ids, prompt_frac, specaug
        self.negs = negs or {}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, text = self.items[i]
        if path.endswith(".flac"):
            x, _ = sf.read(path, dtype="float32")
        else:
            x = load_audio(path)
        x = x[: 30 * 16000]
        feats = self.proc.feature_extractor(x, sampling_rate=16000, return_tensors="np").input_features[0]
        if self.specaug:
            feats = feats.copy()
            n_fr = max(1, min(3000, int(len(x) / 160)))
            for _ in range(2):
                f0 = random.randint(0, feats.shape[0] - 27)
                feats[f0:f0 + random.randint(0, 27)] = feats.mean()
                t0 = random.randint(0, max(0, n_fr - 40))
                feats[:, t0:t0 + random.randint(0, 40)] = feats.mean()
        lab = self.tok(" " + text.strip()).input_ids[:440]
        pr = self.prompt_ids if random.random() < self.prompt_frac else []
        negs = [self.tok(" " + n).input_ids[:440] for n in self.negs.get(Path(path).stem, [])]
        return feats, pr + lab, [-100] * len(pr) + lab, ([lab] + negs) if negs else []


def near_misses(nbest_files, refs, k, max_dist):
    """{stem: up to k own-N-best hypotheses that differ from the reference after the official normaliser and are
    within max_dist word edits per reference word (near-misses, not garbage)}."""
    def lev(r, h):
        prev = list(range(len(h) + 1))
        for i, x in enumerate(r, 1):
            cur = [i] + [0] * len(h)
            for j, y in enumerate(h, 1):
                cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
            prev = cur
        return prev[-1]
    out = {}
    for fp in nbest_files:
        for line in open(fp, encoding="utf-8"):
            d = json.loads(line)
            if d["utt_id"] not in refs:
                continue
            rt, keep, seen = official_normalize(refs[d["utt_id"]]).split(), [], set()
            for h in d["hyps"]:
                ht = official_normalize(h).split()
                if not ht or ht == rt or tuple(ht) in seen or lev(rt, ht) > max_dist * max(1, len(rt)):
                    continue
                seen.add(tuple(ht))
                keep.append(h.strip())
            if keep:
                out[d["utt_id"]] = keep[:k]
    return out


def make_collate(pad_id, dtype):
    def collate(b):
        feats = torch.tensor(np.stack([x[0] for x in b]), dtype=dtype)
        L = max(len(x[1]) for x in b)
        ids = torch.full((len(b), L), pad_id, dtype=torch.long)
        lab = torch.full((len(b), L), -100, dtype=torch.long)
        for i, (_, a, l, _) in enumerate(b):
            ids[i, : len(a)] = torch.tensor(a)
            lab[i, : len(l)] = torch.tensor(l)
        # contrastive rows: [reference, near-miss...] for each sample that has near-misses (never with the prompt)
        rows = [(i, s) for i, x in enumerate(b) for s in x[3]]
        if not rows:
            return feats, ids[:, :-1], lab[:, 1:], None
        Lc = max(len(s) for _, s in rows)
        cid = torch.full((len(rows), Lc), pad_id, dtype=torch.long)
        clab = torch.full((len(rows), Lc), -100, dtype=torch.long)
        for r, (_, s) in enumerate(rows):
            cid[r, : len(s)] = torch.tensor(s)
            clab[r, 4: len(s)] = torch.tensor(s[4:])  # score text + eot only (skip sot/lang/task/notimestamps)
        return feats, ids[:, :-1], lab[:, 1:], (torch.tensor([i for i, _ in rows]), cid[:, :-1], clab[:, 1:])
    return collate


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--heldout", default="1", help="dev fold held out ('' = train on all dev)")
    ap.add_argument("--folds", default=str(ROOT / "configs/folds_comp_dev_spen.csv"))
    ap.add_argument("--segments", default=str(ROOT / "data/processed/miami_segments.csv"))
    ap.add_argument("--seg-dir", default=str(ROOT / "data/interim/miami16k"))
    ap.add_argument("--filter-csv", default="")
    ap.add_argument("--max-wer", type=float, default=0.4)
    ap.add_argument("--miami-frac", type=float, default=1.0)
    ap.add_argument("--dev-repeat", type=int, default=4)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--lang", default="es")
    ap.add_argument("--prompt-frac", type=float, default=0.5)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--no-specaug", action="store_true")
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--cuda-mem-fraction", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dev-dir", default=str(DEV))
    ap.add_argument("--out-root", default=str(ROOT / "artifacts/whisper_ft"))
    ap.add_argument("--dtype", default="auto", help="bf16 | fp16 | auto (bf16 if supported, else fp16 + GradScaler)")
    ap.add_argument("--base", default="openai/whisper-large-v3")
    ap.add_argument("--exclude-convos", default="", help="file with Miami convo_ids to exclude (hold-out)")
    ap.add_argument("--init-adapter", default="", help="PEFT adapter dir to continue from (same r/alpha)")
    ap.add_argument("--neg-jsonl", default="", help="comma-separated N-best JSONL files ({utt_id, hyps}) for near-misses")
    ap.add_argument("--cl-weight", type=float, default=0.1)
    ap.add_argument("--cl-k", type=int, default=4)
    ap.add_argument("--cl-max-dist", type=float, default=0.4)
    ap.add_argument("--resume", action="store_true", help="resume latest complete optimizer, scheduler, sampler and RNG checkpoint "
                    "(requires identical inputs, code and training package versions)")
    ap.add_argument("--stop-after-step", type=int, default=0)
    ap.add_argument("--no-export", action="store_true", help="save final adapter but skip merged HF export")
    a = ap.parse_args(argv)
    if a.workers != 0: raise SystemExit("full-state training requires --workers 0")
    if a.resume and a.init_adapter: raise SystemExit("resume and init-adapter are mutually exclusive")
    if a.stop_after_step and (a.stop_after_step >= a.steps or not a.save_every or a.stop_after_step % a.save_every):
        raise SystemExit("stop-after-step must be below steps and a checkpoint boundary")
    dev_dir = Path(a.dev_dir)

    from peft import LoraConfig, get_peft_model
    from transformers import WhisperForConditionalGeneration, WhisperProcessor, get_cosine_schedule_with_warmup

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if a.cuda_mem_fraction:
        torch.cuda.set_per_process_memory_fraction(a.cuda_mem_fraction, 0)
    use_bf16 = a.dtype == "bf16" or (a.dtype == "auto" and torch.cuda.is_bf16_supported(including_emulation=False))
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=not use_bf16)
    out = Path(a.out_root) / a.run
    if out.exists() and not a.resume: raise SystemExit("run already exists; choose a fresh run or --resume")
    if a.resume and not out.exists(): raise SystemExit("cannot resume a missing run")
    out.mkdir(parents=True, exist_ok=True)
    (out / (f"resume_config_{time.time_ns()}.json" if a.resume else "config.json")).write_text(json.dumps(vars(a), indent=1), encoding="utf-8")

    filt = {r["seg_id"]: r for r in read_csv(a.filter_csv)} if a.filter_csv else {}
    items = []
    excl = set(Path(a.exclude_convos).read_text(encoding="utf-8").split()) if a.exclude_convos else set()
    for r in read_csv(a.segments):
        if r["convo_id"] in excl:
            continue
        p = Path(a.seg_dir) / f"{r['seg_id']}.flac"
        f = filt.get(r["seg_id"])
        if not p.exists() or (f is not None and int(f["words"]) and int(f["errors"]) / int(f["words"]) > a.max_wer):
            continue
        items.append((str(p), r["text"]))
    random.shuffle(items)
    items = items[: int(len(items) * a.miami_frac)]
    n_miami = len(items)
    folds = {r["utt_id"]: r["fold"] for r in read_csv(a.folds)}
    meta = read_csv(dev_dir / "metadata.tsv", "\t")
    dev_train = [(str(dev_dir / "clips" / m["audio_filename"]), m["transcript"]) for m in meta
                 if folds.get(Path(m["audio_filename"]).stem) != a.heldout]
    # Whisper sees at most 30 s: a longer clip would be cut while keeping its full transcript (text without audio,
    # which teaches hallucination). Drop such clips (dev has 5 > 30 s; Miami segments are <= 25 s).
    n0 = len(dev_train)
    dev_train = [(p, t) for p, t in dev_train if sf.info(p).duration <= 30.0]
    print(f"dev clips > 30 s dropped: {n0 - len(dev_train)}", flush=True)
    items += dev_train * a.dev_repeat
    random.shuffle(items)
    print(f"train items: miami {n_miami}, dev {len(dev_train)} x{a.dev_repeat}", flush=True)

    proc = WhisperProcessor.from_pretrained(a.base)
    tok = proc.tokenizer
    tok.set_prefix_tokens(language={"es": "spanish", "en": "english"}[a.lang], task="transcribe", predict_timestamps=False)
    prompt_ids = tok.get_prompt_ids(PROMPT2).tolist()
    negs = {}
    if a.neg_jsonl:
        refs = {Path(p).stem: t for p, t in items}
        negs = near_misses(a.neg_jsonl.split(","), refs, a.cl_k, a.cl_max_dist)
        print(f"near-misses: {len(negs)} of {len(refs)} distinct items, {sum(map(len, negs.values()))} hyps", flush=True)
    ds = DS(items, proc, tok, prompt_ids, a.prompt_frac, not a.no_specaug, negs)
    from lit_nah import checkpoints
    def input_sha(path):
        h = hashlib.sha256()
        with Path(path).open("rb") as f:
            for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""): h.update(chunk)
        return h.hexdigest()
    if not Path(a.base).is_dir(): raise SystemExit("resolve --base to a local snapshot first (scripts/resolve_whisper_base.py)")
    files = {"miami_manifest": Path(a.segments), "folds": Path(a.folds), "dev_metadata": dev_dir / "metadata.tsv",
             "trainer": Path(__file__), "checkpoints_code": Path(__file__).parent / "lit_nah/checkpoints.py",
             "audio_code": Path(__file__).parent / "lit_nah/audio.py", "normalizer_code": Path(__file__).parent / "lit_nah/textnorm.py", "loss_code": Path(__file__).parent / "lit_nah/losses.py"}
    if a.exclude_convos: files["excluded_conversations"] = Path(a.exclude_convos)
    if a.filter_csv: files["miami_filter"] = Path(a.filter_csv)
    if a.neg_jsonl:
        for i, name in enumerate(a.neg_jsonl.split(",")): files[f"negative/{i}"] = Path(name)
    if a.init_adapter:
        for f in Path(a.init_adapter).iterdir():
            if f.is_file() and f.suffix in (".json", ".safetensors"): files["init/" + f.name] = f
    for f in Path(a.base).iterdir():
        if f.is_file() and f.suffix in (".json", ".txt", ".bin", ".safetensors"): files["base/" + f.name] = f
    order = []
    for name, text in items:
        f = Path(name)
        kind = "miami" if f.suffix == ".flac" else "dev"
        key = f"audio/{kind}/{f.name}"
        if key in files and files[key].resolve() != f.resolve(): raise ValueError("ambiguous audio identity")
        files[key] = f
        order.append((key, text))
    print(f"hashing {len(files)} training inputs for complete resume safety", flush=True)
    hashes = {key: input_sha(f) for key, f in sorted(files.items())}
    excluded_args = {"resume", "stop_after_step", "no_export", "run", "out_root", "base", "segments", "folds",
                     "dev_dir", "seg_dir", "exclude_convos", "filter_csv", "init_adapter", "neg_jsonl"}
    sig_args = {k: v for k, v in vars(a).items() if k not in excluded_args}
    versions = {n: importlib.metadata.version(n) for n in ("torch", "transformers", "peft", "numpy", "soundfile")}
    identity = {"args": sig_args, "files": hashes, "versions": versions, "dtype": str(dtype),
                "sample_order_sha256": hashlib.sha256(json.dumps(order).encode()).hexdigest(),
                "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"]}
    signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cp = checkpoints.latest(out) if a.resume else None
    if a.resume and cp is None: raise SystemExit("no complete checkpoint; legacy adapters require an explicit new --init-adapter run")
    resume_state = checkpoints.load(cp, signature) if cp else None
    first_step = int(resume_state["step"]) if resume_state else 0
    indices = checkpoints.schedule(len(items), a.batch, a.steps * a.accum * a.batch, a.seed)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch,
        sampler=indices[first_step * a.accum * a.batch:], num_workers=0,
        collate_fn=make_collate(tok.pad_token_id, dtype), drop_last=True)
    fingerprint_path = out / (f"resume_inputs_{time.time_ns()}.json" if a.resume else "training_inputs.json")
    fingerprint_path.write_text(json.dumps({"signature": signature, "resolved_paths": {k: str(f.resolve()) for k, f in files.items()}, **identity}, indent=2), encoding="utf8")

    model = WhisperForConditionalGeneration.from_pretrained(a.base, torch_dtype=dtype).cuda()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=0.05,
                                             target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    start = 0
    if a.init_adapter:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        res = set_peft_model_state_dict(model, load_file(str(Path(a.init_adapter) / "adapter_model.safetensors")))
        assert not getattr(res, "unexpected_keys", []), "adapter keys do not match"
        print(f"initialised from {a.init_adapter}", flush=True)
    if resume_state:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        loaded = set_peft_model_state_dict(model, load_file(str(cp / "adapter_model.safetensors")))
        if getattr(loaded, "unexpected_keys", []): raise ValueError("checkpoint adapter keys do not match")
        start = first_step
        print(f"full-state resume at step {start}", flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, max(1, a.steps // 10), a.steps)
    if resume_state:
        opt.load_state_dict(resume_state["optimizer"])
        sched.load_state_dict(resume_state["scheduler"])
        scaler.load_state_dict(resume_state["scaler"])

    model.train()
    step, t0, it, log = start, time.time(), iter(dl), []
    if resume_state: checkpoints.restore_rng(resume_state)
    encoder = model.get_encoder()
    while step < a.steps:
        tot = tot_cl = 0.0
        for _ in range(a.accum):
            try:
                feats, dec, lab, cl = next(it)
            except StopIteration:
                it = iter(dl)
                feats, dec, lab, cl = next(it)
            with torch.autocast("cuda", dtype=dtype):
                enc = encoder(feats.cuda()).last_hidden_state  # one encoder pass shared by CE and the contrastive term
                o = model(encoder_outputs=(enc,), decoder_input_ids=dec.cuda())
            loss = label_smoothed_cross_entropy(o.logits, lab.cuda(), a.label_smoothing)
            if cl is not None and a.cl_weight > 0:
                si, cid, clab = (t.cuda() for t in cl)
                with torch.autocast("cuda", dtype=dtype):
                    oc = model(encoder_outputs=(enc[si],), decoder_input_ids=cid)
                m = clab != -100
                tlp = torch.log_softmax(oc.logits.float(), -1).gather(-1, clab.clamp(min=0).unsqueeze(-1)).squeeze(-1)
                seq = (tlp * m).sum(1) / m.sum(1).clamp(min=1)  # length-normalised sequence log-likelihood
                groups = [seq[si == s_] for s_ in si.unique()]  # row 0 of each group = reference (collate order)
                lcl = torch.stack([torch.logsumexp(g, 0) - g[0] for g in groups]).mean()  # InfoNCE, beta = 1
                loss = loss + a.cl_weight * lcl
                tot_cl += lcl.item() / a.accum
            scaler.scale(loss / a.accum).backward()
            tot += loss.item() / a.accum
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % 20 == 0 or step == 1 or step == a.steps:
            log.append({"step": step, "loss": round(tot, 4), "cl": round(tot_cl, 4), "lr": sched.get_last_lr()[0], "t": round(time.time() - t0)})
            print(json.dumps(log[-1]), flush=True)
            with (out / "train_events.jsonl").open("a", encoding="utf8") as events: events.write(json.dumps(log[-1]) + "\n")
        if (a.save_every and step % a.save_every == 0) or step == a.steps:
            checkpoints.save(out, step, model, opt, sched, scaler, signature)
        if a.stop_after_step and step == a.stop_after_step:
            print(f"stopped after complete checkpoint {step}", flush=True)
            return 0
    (out / "train_log.json").write_text(json.dumps(log), encoding="utf-8")
    model.save_pretrained(out / "lora_final")
    if a.no_export: return 0
    merged = model.merge_and_unload().to(torch.float16)
    merged.save_pretrained(out / "merged", safe_serialization=True)
    proc.save_pretrained(out / "merged")
    print(f"done in {time.time() - t0:.0f}s -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
