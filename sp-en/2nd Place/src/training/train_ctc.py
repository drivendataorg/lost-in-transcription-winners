#!/usr/bin/env python3
"""Fine-tune a wav2vec2-family CTC model (converted omniASR, MMS, XLS-R, w2v-BERT 2.0).

Usage
-----
    python scripts/train_ctc.py --config configs/omni1b_ctc_all.json [--fold 0 --n-folds 5]
                                [--output-dir artifacts/omni1b_f0] [--set lr=5e-5 --set augment.noise_prob=0.3]

* The config is JSON (see ``DEFAULTS`` below for every key; ``configs/*.json`` for examples).
* ``--fold k --n-folds N --group-col convo_id`` holds out the conversations of fold ``k``
  of the ``cv.source`` rows (default ``comp_dev``): they are removed from training and
  become the validation set. The assignment is the one of ``scripts/make_folds.py``
  (or ``--folds-csv``).
* Without a fold, validation uses ``val_manifest`` + ``val_filter``; any validation
  ``utt_id`` is always removed from training (leak guard). ``val_manifest: null`` trains
  "blind" (final all-data run); ``best/`` is then the final step.
* Outputs in ``output_dir``: ``train_log.jsonl`` (loss / lr / aggregate val WER & CER and
  per-language WER only; never transcripts), ``best/`` (model dir per
  ``lit_nah.modeldir``: HF model + ``lit_vocab.json`` + ``lit_preproc.json`` +
  ``lit_train_info.json``), ``last/`` (same + ``training_state.pt`` for resuming; a run
  restarted with the same ``output_dir`` resumes automatically, ``--no-resume`` to start
  over), optional ``checkpoint-<step>/`` snapshots (``save_total_limit``).

Running on your GPU (Windows or Linux)
--------------------------------------
    uv venv -p 3.12 .venv
    uv pip install -p .venv torch --index-url https://download.pytorch.org/whl/cu128   # match your driver
    uv pip install -p .venv "transformers>=4.46,<5" soundfile scipy numpy pyctcdecode kenlm
    .venv\\Scripts\\python scripts\\train_ctc.py --config configs\\omni300m_ctc_quick.json --fold 0

Keep ``num_workers`` 0-4 on Windows (workers are spawned; everything is picklable). The
effective batch is ``max_batch_seconds`` of padded audio x ``grad_accum``.

Expected VRAM (estimates, NOT measured here; bf16 autocast, AdamW fp32 states, frozen CNN):

=====================  ===================  ===========================================
model                  no grad ckpt         gradient_checkpointing=true
=====================  ===================  ===========================================
omniASR CTC 300M       ~12-16 GB @ 100 s    ~8 GB @ 200 s batch
omniASR CTC 1B / MMS   ~40 GB @ 100 s       ~20-24 GB @ 200 s batch (fits 24 GB with
                                            max_batch_seconds 120-150 + grad_accum 2)
w2v-BERT 2.0 (600M)    ~20 GB @ 100 s       ~12 GB @ 200 s batch
=====================  ===================  ===========================================

Weights + AdamW states alone take ~16 bytes/param (1B -> ~16 GB), so a 1B model needs a
24 GB card at minimum; on 16 GB use the 300M model. If you hit OOM, lower
``max_batch_seconds`` (and raise ``grad_accum``) or ``max_dur``.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lit_nah import ctc as C  # noqa: E402
from lit_nah import decoding as D  # noqa: E402
from lit_nah.folds import assign_folds, read_folds_csv, row_matches  # noqa: E402
from lit_nah.manifests import read_manifest  # noqa: E402
from lit_nah.metrics import corpus_cer, corpus_wer, grouped_wer  # noqa: E402
from lit_nah.modeldir import INFO_FILE, save_preproc, save_vocab  # noqa: E402

DEFAULTS: dict = {
    "base_model": None,  # local dir or hub id
    "target_lang": None,  # MMS adapter language (mms-1b-all) if any
    "preproc": "auto",  # auto | layernorm | w2v_bert
    "train_manifests": [],  # [{"path", "weight", "filter"}]
    "source_weights": {},  # optional extra multiplier per `source` column value
    "val_manifest": None,
    "val_filter": None,
    "cv": {"source": "comp_dev", "n_folds": 5, "group_col": "convo_id", "strat_col": "language",
           "fold": None, "folds_csv": None, "seed": 0},
    "output_dir": "artifacts/ctc_run",
    "labels": {"min_char_count": 1, "extra_chars": "", "text_col": "text", "include_val_text": True,
               "from_vocab": None},
    "min_dur": 0.5,
    "max_dur": 30.0,
    "max_chars_per_sec": 30.0,
    "optimizer": "adamw",  # adamw | manual_adamw
    "lr": 3e-5,
    "lr_head": 1e-3,
    "weight_decay": 0.0,
    "betas": [0.9, 0.98],
    "adam_eps": 1e-8,
    "schedule": "linear_cosine",  # linear_cosine | tri_stage
    "warmup_steps": 500,
    "min_lr_ratio": 0.05,  # linear_cosine floor
    "hold_ratio": 0.4,  # tri_stage
    "init_lr_scale": 0.01,  # tri_stage
    "final_lr_scale": 0.05,  # tri_stage
    "max_steps": 10000,
    "freeze_encoder_steps": 0,  # train only lm_head first (useful for a fresh head)
    "max_batch_seconds": 200.0,
    "max_batch_items": 64,
    "grad_accum": 1,
    "max_grad_norm": 1.0,
    "bf16": True,
    "fp16": False,
    "gradient_checkpointing": False,
    "freeze_feature_encoder": True,
    "model_overrides": {"mask_time_prob": 0.05, "mask_time_length": 10, "mask_feature_prob": 0.0,
                        "mask_feature_length": 64, "layerdrop": 0.05, "activation_dropout": 0.1,
                        "hidden_dropout": 0.0, "attention_dropout": 0.0, "feat_proj_dropout": 0.0,
                        "final_dropout": 0.0},
    "augment": {},
    "seed": 42,
    "num_workers": 0,
    "mp_context": None,  # DataLoader worker start method (None = OS default; "spawn" = Windows behaviour)
    "device": "auto",
    # Cap the caching allocator below physical VRAM. On Windows (WDDM) the driver otherwise spills
    # into shared system memory when VRAM is full and training slows to a crawl instead of OOM-ing.
    "cuda_mem_fraction": None,
    # {"r": 32, "alpha": 64, "dropout": 0.05, "unfreeze_top": 0, "targets": [...]}; None = full fine-tune
    "lora": None,
    # intermediate CTC: {"layer": 0 (=middle) | k, "weight": 0.3}; None = off
    "inter_ctc": None,
    # SR-CTC (arXiv 2410.05101): {"beta": 0.2, "kernel": [0.25, 0.5, 0.25]}; None = off (see sr_ctc_kl)
    "sr_ctc": None,
    "log_every": 25,
    "eval_every": 500,
    "save_every": None,  # default: eval_every
    "save_best": True,
    "save_total_limit": 0,  # >0 keeps that many checkpoint-<step>/ snapshots
    "early_stopping_patience": 0,  # evals without improvement; 0 = off
    "early_stopping_min_delta": 0.0,
    "eval_max_batch_seconds": 120.0,  # conservative: a 240 s eval batch OOMed a 24 GB card mid-run (JV2, 2026-09-29)
    "eval_chunk_s": 30.0,
    "eval_overlap_s": 2.0,
    "eval_ref_col": "text_raw",  # official WER vs raw transcript (falls back to `text`)
    "cache_val_audio": True,
}


# --------------------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------------------


def deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k not in ("augment", "source_weights", "val_filter"):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def set_path(cfg: dict, dotted: str, raw: str) -> None:
    try:
        val = json.loads(raw)
    except json.JSONDecodeError:
        val = raw
    keys = dotted.split(".")
    d = cfg
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = val


def load_config(path: str | None, sets: list[str] | None = None) -> dict:
    user = json.loads(Path(path).read_text(encoding="utf-8")) if path else {}
    unknown = set(user) - set(DEFAULTS) - {"_comment", "description"}
    if unknown:
        raise SystemExit(f"unknown config keys: {sorted(unknown)}")
    cfg = deep_update(DEFAULTS, user)
    for s in sets or []:
        k, _, v = s.partition("=")
        set_path(cfg, k.strip(), v)
    return cfg


def sha256_file(p: str | Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------------------
# data selection
# --------------------------------------------------------------------------------------


def select_rows(cfg: dict) -> tuple[list[dict], list[dict], dict]:
    """-> (train rows with `_weight`, val rows, provenance info)."""
    info: dict = {"manifests": {}}
    train: list[dict] = []
    for ent in cfg["train_manifests"]:
        p = ent["path"]
        rows = read_manifest(p)
        info["manifests"][str(p)] = sha256_file(p)
        w = float(ent.get("weight", 1.0))
        kept = [dict(r, _weight=w) for r in rows if row_matches(r, ent.get("filter"))]
        train += kept
    val: list[dict] = []
    val_all: list[dict] = []
    if cfg.get("val_manifest"):
        vp = cfg["val_manifest"]
        val_all = read_manifest(vp)
        info["manifests"][str(vp)] = sha256_file(vp)
        val = [r for r in val_all if row_matches(r, cfg.get("val_filter"))]

    cv = cfg["cv"]
    if cv.get("fold") is not None:
        src = cv["source"]
        k = int(cv["fold"])
        pool = [r for r in (val_all or train) if r.get("source") == src]
        uniq = {r["utt_id"]: r for r in pool}
        if cv.get("folds_csv"):
            folds = read_folds_csv(cv["folds_csv"])
            info["folds_csv_sha256"] = sha256_file(cv["folds_csv"])
        else:
            folds = assign_folds(list(uniq.values()), int(cv["n_folds"]), cv.get("group_col", "convo_id"),
                                 cv.get("strat_col", "language"), int(cv.get("seed", 0)))
        held = {u for u, f in folds.items() if f == k}
        val = [r for r in uniq.values() if r["utt_id"] in held and row_matches(r, cfg.get("val_filter"))]
        n0 = len(train)
        train = [r for r in train if not (r.get("source") == src and folds.get(r["utt_id"]) == k)]
        info["cv"] = {"fold": k, "n_folds": int(cv["n_folds"]), "group_col": cv.get("group_col"),
                      "held_out_utts": len(val), "removed_from_train": n0 - len(train)}
    vids = {r["utt_id"] for r in val}
    n0 = len(train)
    train = [r for r in train if r["utt_id"] not in vids]
    info["leak_guard_removed"] = n0 - len(train)
    return train, val, info


# --------------------------------------------------------------------------------------
# optimiser / schedule
# --------------------------------------------------------------------------------------


def _manual_adamw_cls():
    import torch

    class ManualAdamW(torch.optim.Optimizer):
        """Minimal AdamW (decoupled weight decay), fallback when torch.optim.AdamW is unavailable."""

        def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
            super().__init__(params, dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay))

        @torch.no_grad()
        def step(self, closure=None):
            for g in self.param_groups:
                b1, b2 = g["betas"]
                for p in g["params"]:
                    if p.grad is None:
                        continue
                    st = self.state[p]
                    if not st:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    st["step"] += 1
                    t = st["step"]
                    grad = p.grad.float()
                    if g["weight_decay"]:
                        p.mul_(1 - g["lr"] * g["weight_decay"])
                    st["exp_avg"].mul_(b1).add_(grad, alpha=1 - b1)
                    st["exp_avg_sq"].mul_(b2).addcmul_(grad, grad, value=1 - b2)
                    denom = (st["exp_avg_sq"] / (1 - b2 ** t)).sqrt_().add_(g["eps"])
                    p.addcdiv_((st["exp_avg"] / (1 - b1 ** t)).to(p.dtype), denom.to(p.dtype), value=-g["lr"])
            return None

    return ManualAdamW


def make_optimizer(model, cfg: dict):
    head, enc_decay, enc_nodecay = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("lm_head.") or ".lm_head." in n:
            head.append(p)
        elif p.ndim < 2 or "norm" in n.lower() or n.endswith(".bias") or "masked_spec_embed" in n:
            enc_nodecay.append(p)
        else:
            enc_decay.append(p)
    wd = float(cfg["weight_decay"])
    groups = [
        {"params": enc_decay, "lr": cfg["lr"], "weight_decay": wd, "name": "encoder"},
        {"params": enc_nodecay, "lr": cfg["lr"], "weight_decay": 0.0, "name": "encoder_nodecay"},
        {"params": head, "lr": cfg["lr_head"], "weight_decay": wd, "name": "head"},
    ]
    groups = [g for g in groups if g["params"]]
    for g in groups:
        g["base_lr"] = g["lr"]
    kw = dict(betas=tuple(cfg["betas"]), eps=float(cfg["adam_eps"]))
    if cfg["optimizer"] == "adamw8bit":  # 8-bit Adam states reduce memory use for full fine-tuning.
        import bitsandbytes as bnb

        return bnb.optim.AdamW8bit(groups, **kw), "bnb.optim.AdamW8bit"
    if cfg["optimizer"] == "adamw":
        try:
            from torch.optim import AdamW

            return AdamW(groups, **kw), "torch.optim.AdamW"
        except Exception as e:  # host policy may block parts of torch.optim
            print(f"[warn] torch.optim.AdamW unavailable ({type(e).__name__}); using manual AdamW")
    return _manual_adamw_cls()(groups, **kw), "manual_adamw"


def lr_factor(step: int, cfg: dict) -> float:
    W, T = int(cfg["warmup_steps"]), max(1, int(cfg["max_steps"]))
    if cfg["schedule"] == "tri_stage":
        init = float(cfg["init_lr_scale"])
        if step < W:
            return init + (1 - init) * step / max(1, W)
        hold_end = W + int(cfg["hold_ratio"] * T)
        if step < hold_end:
            return 1.0
        decay_steps = max(1, T - hold_end)
        return math.exp(math.log(float(cfg["final_lr_scale"])) * min(1.0, (step - hold_end) / decay_steps))
    if step < W:
        return (step + 1) / max(1, W)
    prog = min(1.0, (step - W) / max(1, T - W))
    mn = float(cfg["min_lr_ratio"])
    return mn + (1 - mn) * 0.5 * (1 + math.cos(math.pi * prog))


def apply_lr(opt, step: int, cfg: dict) -> None:
    f = lr_factor(step, cfg)
    for g in opt.param_groups:
        frozen = step < int(cfg["freeze_encoder_steps"]) and g.get("name", "").startswith("encoder")
        g["lr"] = 0.0 if frozen else g["base_lr"] * f


# --------------------------------------------------------------------------------------
# save / load
# --------------------------------------------------------------------------------------


def _replace_dir(tmp: Path, final: Path) -> None:
    old = final.with_name(final.name + ".old")
    if old.exists():
        shutil.rmtree(old, ignore_errors=True)
    if final.exists():
        os.replace(final, old)
    os.replace(tmp, final)
    shutil.rmtree(old, ignore_errors=True)


def apply_lora(model, lc: dict):
    """LoRA on the transformer (attention + FFN), full training of lm_head and, optionally, of the
    top ``unfreeze_top`` encoder layers. Everything else is frozen."""
    from peft import LoraConfig, get_peft_model

    targets = lc.get("targets", ["q_proj", "k_proj", "v_proj", "out_proj", "intermediate_dense", "output_dense"])
    n_layers = model.config.num_hidden_layers
    top = int(lc.get("unfreeze_top", 0))
    full_layers = [f"wav2vec2.encoder.layers.{i}" for i in range(n_layers - top, n_layers)]
    # LoRA only in the layers that are not fully trained
    target_re = rf"wav2vec2\.encoder\.layers\.(?:{'|'.join(str(i) for i in range(n_layers - top))})\..*\.({'|'.join(targets)})$"
    conf = LoraConfig(r=int(lc.get("r", 32)), lora_alpha=int(lc.get("alpha", 64)), lora_dropout=float(lc.get("dropout", 0.05)),
                      use_dora=bool(lc.get("dora", False)),
                      target_modules=target_re, modules_to_save=["lm_head"] + full_layers)
    # peft calls enable_input_require_grads for gradient checkpointing; wav2vec2 has no input embeddings
    # and our checkpointing is non-reentrant (inputs need no grad), so make it a no-op.
    model.enable_input_require_grads = lambda: None
    pm = get_peft_model(model, conf)
    n_tr = sum(p.numel() for p in pm.parameters() if p.requires_grad)
    print(f"[lora] r={conf.r} alpha={conf.lora_alpha} unfreeze_top={top} trainable={n_tr / 1e6:.1f}M")
    return pm


def inter_ctc_loss(model, out_, batch: dict, layer: int):
    """Intermediate CTC (Lee & Watanabe 2021): CTC on a mid encoder layer through the shared lm_head.
    ``layer`` = 1-based encoder layer (0 = middle)."""
    import torch
    import torch.nn.functional as F

    base = model.get_base_model() if hasattr(model, "peft_config") else model
    hs_all = out_.hidden_states
    k = layer if layer > 0 else (len(hs_all) - 1) // 2
    hs = hs_all[k]
    if getattr(base.config, "do_stable_layer_norm", False):
        hs = base.wav2vec2.encoder.layer_norm(hs)
    logits = base.lm_head(base.dropout(hs))
    labels = batch["labels"]
    att = batch.get("attention_mask")
    x = batch.get("input_values", batch.get("input_features"))
    raw_len = att.sum(-1) if att is not None else torch.full((x.shape[0],), x.shape[1], device=x.device)
    in_len = base._get_feat_extract_output_lengths(raw_len).to(torch.long).clamp(max=logits.shape[1])
    mask = labels >= 0
    lp = F.log_softmax(logits, dim=-1, dtype=torch.float32).transpose(0, 1)
    with torch.backends.cudnn.flags(enabled=False):
        return F.ctc_loss(lp, labels.masked_select(mask), in_len, mask.sum(-1), blank=base.config.pad_token_id,
                          reduction=base.config.ctc_loss_reduction, zero_infinity=base.config.ctc_zero_infinity)


SR_CTC_KERNEL = (0.25, 0.5, 0.25)


def sr_ctc_kl(logits, out_len, target_len, kernel=SR_CTC_KERNEL, reduction: str = "mean"):
    """SR-CTC regulariser (arXiv 2410.05101): sum_t KL( sg(smooth(p_t)) || p_t ) per utterance, reduced like the CTC loss.

    ``p_t = softmax(logits)`` (fp32); ``smooth`` = depth-wise convolution over time of the per-frame PROBABILITY
    distributions with ``kernel`` (odd length, normalised to sum 1). The smoothed distribution is the stop-gradient
    target (built from ``p.detach()``), so the gradient flows only through ``log p_t``. Edges: **replicate padding**
    at both ends of each utterance's VALID frames (frame 0 and frame ``out_len-1``; padded frames are never used
    as neighbours), so every smoothed frame is a convex combination of valid distributions. Padded frames
    (t >= out_len) are masked out of the sum. Reduction mirrors ``F.ctc_loss``: "mean" = per-utterance sum over
    valid frames / target length (clamped >= 1), then mean over the batch (the HF/lit_nah setting); "sum" = total
    sum. Dividing by the same target length as the CTC term keeps ``beta`` the per-utterance KL/CTC ratio of the paper.
    """
    import torch
    import torch.nn.functional as F

    k = torch.as_tensor(kernel, dtype=torch.float32, device=logits.device)
    if k.ndim != 1 or k.numel() % 2 == 0:
        raise ValueError("sr_ctc kernel must be 1-D with odd length")
    k = k / k.sum()
    lp = F.log_softmax(logits.float(), dim=-1)  # (B, T, V)
    B, T, V = lp.shape
    p = lp.detach().exp()
    out_len = out_len.to(torch.long).clamp(min=1, max=T)
    t = torch.arange(T, device=lp.device)[None, :]
    hi = (out_len - 1)[:, None]
    h = k.numel() // 2
    q = torch.zeros_like(p)
    for j in range(k.numel()):
        idx = torch.minimum((t + j - h).clamp(min=0), hi)  # replicate the first / last VALID frame
        q = q + k[j] * torch.gather(p, 1, idx[..., None].expand(B, T, V))
    kl_t = (torch.special.xlogy(q, q) - q * lp).sum(-1)  # (B, T); q is constant -> grad only via lp
    valid = t < out_len[:, None]
    kl_u = (kl_t * valid).sum(-1)  # (B,)
    if reduction == "mean":
        return (kl_u / target_len.to(kl_u.dtype).clamp(min=1)).mean()
    if reduction == "sum":
        return kl_u.sum()
    raise ValueError(f"unsupported reduction {reduction!r}")


def sr_ctc_term(model, out_, batch: dict, kernel=SR_CTC_KERNEL):
    """SR-CTC KL for a forward pass ``out_`` of ``model`` on ``batch`` (same frame lengths / reduction as its CTC loss)."""
    import torch

    base = model.get_base_model() if hasattr(model, "peft_config") else model
    logits = out_.logits
    att = batch.get("attention_mask")
    x = batch.get("input_values", batch.get("input_features"))
    raw_len = att.sum(-1) if att is not None else torch.full((x.shape[0],), x.shape[1], device=x.device)
    out_len = base._get_feat_extract_output_lengths(raw_len).to(torch.long).clamp(max=logits.shape[1])
    tgt_len = (batch["labels"] >= 0).sum(-1)
    return sr_ctc_kl(logits, out_len, tgt_len, kernel, base.config.ctc_loss_reduction)


def compute_loss(model, batch: dict, cfg: dict):
    """Training loss for one micro-batch -> (loss, parts). ``parts`` is empty unless ``sr_ctc`` is on, then
    {"ctc": CTC(+InterCTC) loss, "sr_kl": KL term before beta} (detached). Call inside the autocast context."""
    ic = cfg.get("inter_ctc")
    out_ = model(**batch, output_hidden_states=bool(ic))
    loss = out_.loss
    if ic:  # inside autocast: the mid-layer norm/head must see the same dtype as the forward
        w_ic = float(ic.get("weight", 0.3))
        loss = (1 - w_ic) * loss + w_ic * inter_ctc_loss(model, out_, batch, int(ic.get("layer", 0)))
    sr = cfg.get("sr_ctc")
    if not sr:
        return loss, {}
    kl = sr_ctc_term(model, out_, batch, sr.get("kernel", SR_CTC_KERNEL))
    return loss + float(sr.get("beta", 0.2)) * kl, {"ctc": loss.detach(), "sr_kl": kl.detach()}


def _merged_state_dict(model):
    """Plain HF state dict of a peft model with the LoRA deltas merged in (model left unchanged)."""
    model.merge_adapter()
    try:
        sd = {}
        for k, v in model.get_base_model().state_dict().items():
            if "lora_" in k or ".original_module." in k:
                continue
            k = k.replace(".base_layer.", ".").replace(".modules_to_save.default.", ".")
            sd[k] = v.detach().to("cpu", copy=True)  # copy to CPU: a GPU clone of a 7B state dict OOMs
    finally:
        model.unmerge_adapter()
    return sd


def save_model_dir(model, out: Path, labels, preproc: dict, fe, info: dict, state: dict | None = None) -> None:
    import torch

    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    if hasattr(model, "peft_config"):
        model.get_base_model().save_pretrained(str(tmp), state_dict=_merged_state_dict(model), safe_serialization=True)
    else:
        model.save_pretrained(str(tmp), safe_serialization=True)
    save_vocab(tmp, labels)
    save_preproc(tmp, preproc["kind"], float(preproc.get("eps", 1e-5)), int(preproc.get("sample_rate", 16000)))
    if fe is not None:
        fe.save_pretrained(str(tmp))
    (tmp / INFO_FILE).write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    if state is not None:
        torch.save(state, tmp / "training_state.pt")
    _replace_dir(tmp, out)


def rng_state() -> dict:
    import torch

    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st: dict) -> None:
    import torch

    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


# --------------------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------------------


class ValSet:
    def __init__(self, rows: list[dict], cfg: dict, sr: int):
        from lit_nah.audio import load_audio

        self.rows = rows
        self.cfg = cfg
        self.sr = sr
        self._audio = [load_audio(r["path"], sr) for r in rows] if cfg["cache_val_audio"] else None

    def audio(self, i: int):
        from lit_nah.audio import load_audio

        return self._audio[i] if self._audio is not None else load_audio(self.rows[i]["path"], self.sr)

    def evaluate(self, m: D.CTCModel, amp: str | None) -> dict:
        refs, hyps, langs = [], [], []
        idx = list(range(len(self.rows)))
        for s in range(0, len(idx), 64):
            part = idx[s: s + 64]
            lps = D.infer_logprobs(m, [self.audio(i) for i in part], chunk_s=self.cfg["eval_chunk_s"],
                                   overlap_s=self.cfg["eval_overlap_s"],
                                   max_batch_seconds=self.cfg["eval_max_batch_seconds"], amp=amp)
            for i, lp in zip(part, lps):
                r = self.rows[i]
                refs.append(r.get(self.cfg["eval_ref_col"]) or r.get("text", ""))
                hyps.append(D.greedy_decode_logprobs(lp, m.labels, m.blank_id))
                langs.append(r.get("language", ""))
        w = corpus_wer(refs, hyps)
        return {"val_wer": w["wer"], "val_errors": w["errors"], "val_ref_words": w["ref_words"],
                "val_cer": corpus_cer(refs, hyps), "val_n": len(refs),
                "per_language_wer": {g: round(v["wer"], 5) for g, v in grouped_wer(refs, hyps, langs).items()}}


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------


class EpochBatches:
    """Batch sampler handed to a persistent DataLoader; skips already-seen batches on resume."""

    def __init__(self, sampler: C.DurationBatchSampler):
        self.sampler = sampler
        self.epoch = 0
        self.skip = 0

    def __iter__(self):
        # Do NOT reset self.skip here: a multiprocess DataLoader constructs the batch-sampler iterator more than
        # once, and resetting on the first construction replayed the epoch from its start on resume (audit
        # 2026-09-28: 649 batches replayed). The training loop sets eb.skip explicitly at every epoch start.
        return iter(self.sampler.plan(self.epoch)[self.skip:])

    def __len__(self):
        return max(0, len(self.sampler.plan(self.epoch)) - self.skip)


def log_jsonl(path: Path, rec: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--n-folds", type=int, default=None)
    ap.add_argument("--group-col", default=None)
    ap.add_argument("--folds-csv", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--set", action="append", default=[], help="override a config key: key.sub=JSON")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.set)
    if args.fold is not None:
        cfg["cv"]["fold"] = args.fold
    if args.n_folds is not None:
        cfg["cv"]["n_folds"] = args.n_folds
    if args.group_col:
        cfg["cv"]["group_col"] = args.group_col
    if args.folds_csv:
        cfg["cv"]["folds_csv"] = args.folds_csv
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    if args.max_steps is not None:
        cfg["max_steps"] = args.max_steps
    if args.device:
        cfg["device"] = args.device
    return train(cfg, resume=not args.no_resume)


def train(cfg: dict, resume: bool = True) -> int:
    import torch
    from torch.utils.data import DataLoader

    t_start = time.time()
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "train_log.jsonl"
    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    dev_name = cfg["device"]
    if dev_name == "auto":
        dev_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(dev_name)
    amp = None
    if device.type == "cuda":
        if cfg["cuda_mem_fraction"]:
            torch.cuda.set_per_process_memory_fraction(float(cfg["cuda_mem_fraction"]),
                                                     device.index if device.index is not None else torch.cuda.current_device())
        if cfg["bf16"] and torch.cuda.is_bf16_supported(including_emulation=False):
            amp = "bf16"
        elif cfg["fp16"] or cfg["bf16"]:
            amp = "fp16"
    elif cfg["bf16"] or cfg["fp16"]:
        print("[info] mixed precision disabled on CPU")
    scaler = torch.amp.GradScaler("cuda", enabled=(amp == "fp16"))

    # ---- data
    train_rows, val_rows, prov = select_rows(cfg)
    lc = cfg["labels"]
    last_dir = out / "last"
    resuming = resume and (last_dir / "training_state.pt").exists()
    if resuming:
        labels = json.loads((last_dir / "lit_vocab.json").read_text(encoding="utf-8"))["labels"]
        keep = None
    elif lc.get("from_vocab"):
        labels = json.loads(Path(lc["from_vocab"]).read_text(encoding="utf-8"))["labels"]
        bv = C.base_vocab(cfg["base_model"], cfg["target_lang"])
        keep = None if bv is None else [bv[1]] + [bv[0].get(c) for c in labels[1:]]
    else:
        texts = [r.get(lc["text_col"], "") for r in train_rows]
        if lc.get("include_val_text", True):
            texts += [r.get(lc["text_col"], "") for r in val_rows]
        labels, keep = C.build_labels(texts, cfg["base_model"], min_char_count=int(lc["min_char_count"]),
                                      extra_chars=lc.get("extra_chars", ""), target_lang=cfg["target_lang"])
    train_rows, tstats = C.prepare_rows(train_rows, labels, min_dur=cfg["min_dur"], max_dur=cfg["max_dur"],
                                        max_chars_per_sec=cfg["max_chars_per_sec"], text_col=lc["text_col"])
    if not train_rows:
        raise SystemExit("no training rows left after filtering")
    by_src: dict[str, dict] = {}
    for r in train_rows:
        s = by_src.setdefault(r.get("source", ""), {"n": 0, "hours": 0.0, "weight": r["_weight"]})
        s["n"] += 1
        s["hours"] += r["duration"] / 3600
    print(f"[data] train rows {len(train_rows)} | val rows {len(val_rows)} | labels {len(labels)} | "
          f"dropped {tstats['dropped']} | unknown-char occurrences {sum(tstats['unknown_chars'].values())}")
    for s, v in sorted(by_src.items()):
        print(f"[data]   {s or '?'}: n={v['n']} hours={v['hours']:.2f} weight={v['weight']}")

    # ---- model
    if resuming:
        from transformers import AutoModelForCTC

        # load from a copy: safetensors are memory-mapped and Windows cannot rename a dir
        # with open mappings, while last/ is replaced at the next save
        src = out / "_resume_src"
        shutil.rmtree(src, ignore_errors=True)
        shutil.copytree(last_dir, src, ignore=shutil.ignore_patterns("training_state.pt"))
        model = AutoModelForCTC.from_pretrained(str(src))
        if cfg["freeze_feature_encoder"] and hasattr(model, "freeze_feature_encoder"):
            model.freeze_feature_encoder()
        if cfg["gradient_checkpointing"]:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base_for_fe = str(src)
    else:
        model = C.load_base_model(cfg["base_model"], labels, keep, cfg["model_overrides"],
                                  gradient_checkpointing=cfg["gradient_checkpointing"],
                                  freeze_feature_encoder=cfg["freeze_feature_encoder"],
                                  target_lang=cfg["target_lang"])
        base_for_fe = cfg["base_model"]
    kind = C.preproc_kind_for(model) if cfg["preproc"] == "auto" else cfg["preproc"]
    preproc = {"kind": kind, "eps": 1e-5, "sample_rate": 16000}
    fe = C.load_feature_extractor(base_for_fe, kind)
    if cfg["lora"]:
        if resuming:
            raise SystemExit("resume is not supported with lora; use --no-resume")
        if cfg["lora"].get("base_dtype") == "bf16":  # frozen weights in bf16; trainable ones back to fp32
            model = model.to(torch.bfloat16)
        model = apply_lora(model, cfg["lora"])
        for p in model.parameters():
            if p.requires_grad and p.dtype != torch.float32:
                p.data = p.data.float()
    model.to(device)
    model.train()

    opt, opt_name = make_optimizer(model, cfg)
    aug = C.AugmentConfig.from_dict(cfg["augment"])
    ds = C.CTCDataset(train_rows, preproc, fe, aug, seed=seed)
    sampler = C.DurationBatchSampler(ds.durations, C.row_weights(train_rows, cfg["source_weights"]),
                                     cfg["max_batch_seconds"], cfg["max_batch_items"], seed=seed)
    if not sampler.plan(0):
        raise SystemExit("sampler produced no batches (all weights 0?)")
    eb = EpochBatches(sampler)
    nw = int(cfg["num_workers"])
    loader = DataLoader(ds, batch_sampler=eb, collate_fn=C.CTCCollator.for_preproc(preproc, fe), num_workers=nw,
                        persistent_workers=nw > 0, pin_memory=device.type == "cuda",
                        multiprocessing_context=cfg["mp_context"] if nw > 0 else None)
    valset = ValSet(val_rows, cfg, 16000) if val_rows else None
    wrap = D.CTCModel(model, labels, 0, preproc, fe, "train")

    info_base = {
        "config": cfg, "labels_n": len(labels), "seed": seed, "optimizer": opt_name, "amp": amp,
        "device": str(device), "train_rows": len(train_rows), "val_rows": len(val_rows),
        "train_by_source": {k: {"n": v["n"], "hours": round(v["hours"], 3)} for k, v in by_src.items()},
        "row_filter_stats": {"dropped": tstats["dropped"], "unknown_chars": tstats["unknown_chars"]},
        **prov,
    }

    step, epoch, batch_in_epoch = 0, 0, 0
    best_wer, best_cer, best_step, bad_evals = math.inf, math.inf, -1, 0
    if resuming:
        st = torch.load(last_dir / "training_state.pt", map_location="cpu", weights_only=False)
        opt.load_state_dict(st["optimizer"])
        if st.get("scaler") and scaler.is_enabled():
            scaler.load_state_dict(st["scaler"])
        step, epoch, batch_in_epoch = st["step"], st["epoch"], st["batch_in_epoch"]
        best_wer, best_step, bad_evals = st["best_wer"], st["best_step"], st["bad_evals"]
        best_cer = st.get("best_cer", math.inf)
        es = last_dir / "eval_state.json"
        if es.exists():  # the checkpoint is written before the eval of its step; take that eval's bookkeeping
            e = json.loads(es.read_text(encoding="utf-8"))
            if e.get("step") == step:
                best_wer, best_cer, best_step, bad_evals = e["best_wer"], e["best_cer"], e["best_step"], e["bad_evals"]
        set_rng_state(st["rng"])
        print(f"[resume] from step {step} (epoch {epoch}, batch {batch_in_epoch}), best WER {best_wer:.4f}")
        log_jsonl(log_path, {"event": "resume", "step": step})
    else:
        log_jsonl(log_path, {"event": "start", "labels": len(labels), "train_rows": len(train_rows),
                             "val_rows": len(val_rows), "optimizer": opt_name, "amp": amp})

    save_every = int(cfg["save_every"] or cfg["eval_every"])
    grad_accum = int(cfg["grad_accum"])
    autocast = (torch.autocast("cuda", dtype=torch.bfloat16 if amp == "bf16" else torch.float16)
                if amp else torch.autocast("cpu", enabled=False))

    def snapshot_state():
        return {"step": step, "epoch": epoch, "batch_in_epoch": batch_in_epoch, "best_wer": best_wer,
                "best_cer": best_cer, "best_step": best_step, "bad_evals": bad_evals, "optimizer": opt.state_dict(),
                "scaler": scaler.state_dict() if scaler.is_enabled() else None, "rng": rng_state()}

    def info(extra: dict) -> dict:
        return {**info_base, "step": step, "epoch": epoch, "best_val_wer": None if math.isinf(best_wer) else best_wer,
                "best_step": best_step, "elapsed_s": round(time.time() - t_start, 1), **extra}

    def save_last():
        save_model_dir(model, last_dir, labels, preproc, fe, info({}), snapshot_state())
        lim = int(cfg["save_total_limit"])
        if lim > 0:
            save_model_dir(model, out / f"checkpoint-{step}", labels, preproc, fe, info({}))
            snaps = sorted(out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
            for p in snaps[:-lim]:
                shutil.rmtree(p, ignore_errors=True)

    run_loss, run_n, run_sec, n_bad, micro = 0.0, 0, 0.0, 0, 0
    run_parts: dict[str, float] = {}
    last_gn = float("nan")
    stop = False
    opt.zero_grad(set_to_none=True)
    apply_lr(opt, step, cfg)
    while step < cfg["max_steps"] and not stop:
        eb.epoch, eb.skip = epoch, batch_in_epoch
        sampler.set_epoch(epoch)
        for batch in loader:
            batch_in_epoch += 1
            secs = batch.pop("seconds")
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with autocast:
                loss, parts = compute_loss(model, batch, cfg)
            if not torch.isfinite(loss):
                n_bad += 1
                continue
            scaler.scale(loss / grad_accum).backward()
            run_loss += float(loss.detach())
            for kp, vp in parts.items():  # SR-CTC components (aggregate means only)
                run_parts[kp] = run_parts.get(kp, 0.0) + float(vp)
            run_n += 1
            run_sec += secs
            micro += 1
            if micro % grad_accum:
                continue
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                                float(cfg["max_grad_norm"]))
            last_gn = float(gn)
            if math.isfinite(last_gn):
                scaler.step(opt)
            else:
                n_bad += 1
            scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1
            apply_lr(opt, step, cfg)

            if step % int(cfg["log_every"]) == 0 or step == 1:
                rec = {"step": step, "epoch": epoch, "loss": run_loss / max(run_n, 1), "grad_norm": last_gn,
                       "lr": opt.param_groups[0]["lr"], "lr_head": opt.param_groups[-1]["lr"],
                       "audio_s": round(run_sec, 1), "skipped": n_bad, "elapsed_s": round(time.time() - t_start, 1)}
                if run_parts:  # SR-CTC: "loss" is the total; "ctc_loss" / "sr_kl" (before beta) separately
                    rec["ctc_loss"] = run_parts["ctc"] / max(run_n, 1)
                    rec["sr_kl"] = run_parts["sr_kl"] / max(run_n, 1)
                log_jsonl(log_path, rec)
                print(f"[train] step {step} loss {rec['loss']:.4f} gn {last_gn:.2f} lr {rec['lr']:.2e}/{rec['lr_head']:.2e}"
                      + (f" ctc {rec['ctc_loss']:.4f} sr_kl {rec['sr_kl']:.4f}" if run_parts else ""))
                run_loss, run_n, run_sec, run_parts = 0.0, 0, 0.0, {}

            is_save = step % save_every == 0 or step >= cfg["max_steps"]
            if is_save:  # resumable checkpoint BEFORE eval, so an eval crash (e.g. OOM) never loses the step
                save_last()
            if valset is not None and (step % int(cfg["eval_every"]) == 0 or step >= cfg["max_steps"]):
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                ev = valset.evaluate(wrap, amp)
                model.train()
                improved = (ev["val_wer"] < best_wer - float(cfg["early_stopping_min_delta"])
                            or (ev["val_wer"] == best_wer and ev["val_cer"] < best_cer))  # CER breaks WER ties
                if improved:
                    best_wer, best_cer, best_step, bad_evals = ev["val_wer"], ev["val_cer"], step, 0
                else:
                    bad_evals += 1
                log_jsonl(log_path, {"step": step, "event": "eval", **ev, "best_val_wer": best_wer})
                print(f"[eval] step {step} WER {ev['val_wer']:.4f} CER {ev['val_cer']:.4f} "
                      f"per-lang {ev['per_language_wer']} {'*best*' if improved else ''}")
                if improved and cfg.get("save_best", True):  # save_best false: last/ only (disk; 7B = 13 GB/copy)
                    save_model_dir(model, out / "best", labels, preproc, fe, info({"val": ev}))
                pat = int(cfg["early_stopping_patience"])
                if pat and bad_evals >= pat:
                    print(f"[train] early stopping at step {step} (best {best_wer:.4f} @ {best_step})")
                    stop = True
                if is_save:  # eval bookkeeping (best/bad_evals) for a resume from this step
                    (last_dir / "eval_state.json").write_text(json.dumps(
                        {"step": step, "best_wer": best_wer, "best_cer": best_cer, "best_step": best_step,
                         "bad_evals": bad_evals}), encoding="utf-8")
            if stop and not is_save:
                save_last()
            if step >= cfg["max_steps"] or stop:
                break
        else:
            epoch += 1
            batch_in_epoch = 0
            continue
        break
    shutil.rmtree(out / "_resume_src", ignore_errors=True)
    if valset is None:  # blind run: final weights are "best"
        save_model_dir(model, out / "best", labels, preproc, fe, info({"val": None}))
    log_jsonl(log_path, {"event": "end", "step": step, "best_val_wer": None if math.isinf(best_wer) else best_wer,
                         "best_step": best_step, "elapsed_s": round(time.time() - t_start, 1)})
    saved = out / "best" if valset is None or cfg.get("save_best", True) else last_dir
    print(f"[done] steps {step} best WER {best_wer:.4f} @ {best_step} -> {saved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
