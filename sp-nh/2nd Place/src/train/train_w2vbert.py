"""w2v-BERT 2.0 + CTC head fine-tuning (the architecture-diverse ensemble member).

Source: competition code, originally `src/train/train_w2vbert.py`; logic unchanged (comments scrubbed, paths adapted to this archive).

Fine-tune facebook/w2v-bert-2.0 (600M, MIT, 4.5M h pretraining) with CTC — a DIFFERENT
architecture/pretraining from omniASR, meant as a diverse ROVER member (the 4-model ROVER's
oracle is 0.2988 vs 0.3238 → headroom only exists if members make different errors).

Deployable in the runtime as-is: transformers 4.57.6 ships Wav2Vec2BertForCTC and
SeamlessM4TFeatureExtractor (no fairseq2).

Output layout mirrors the omniASR runs so decode_study.py / the ensemble asr.py reuse work:
    /ckpts/omniasr_runs/<run_id>/{config.json, metrics.jsonl, eval_predictions_*.csv,
                                  hf_best/, hf_avg/, labels.json, val_logprobs.npz}
Vocabulary is laid out like omniASR's: 0 = CTC blank, 1-2 unused, 3 = UNK, 4 = word
delimiter, then characters (so `keep_ids`/pyctcdecode label code applies unchanged).

    modal run --detach src/train/train_w2vbert.py --recipe-id recipe_51b4b431
    modal run --detach src/train/train_w2vbert.py --recipe-id recipe_3f9836a9 --final-mode
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import modal

import pipeline_lib as lib

app = modal.App("nahuatl-train-w2vbert")
data_vol = modal.Volume.from_name(lib.DATA_VOLUME)
ckpt_vol = modal.Volume.from_name(lib.CKPT_VOLUME)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libsndfile1", "ffmpeg")
    .pip_install("torch==2.11.0", "transformers==4.57.6", "safetensors", "numpy>=2.3,<2.5",
                 "soundfile", "librosa", "pandas", "jiwer", "accelerate")
    .env({"HF_HOME": f"{lib.CKPT_MOUNT}/hf_cache"})
    .add_local_python_source("pipeline_lib", "train_omniasr_ctc")
)
RUNS_ROOT = f"{lib.CKPT_MOUNT}/omniasr_runs"
SPECIALS = ["[PAD]", "<s>", "</s>", "[UNK]", "|"]


class Clips:
    def __init__(self, paths, cache):
        self.paths, self.cache = paths, cache

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return i, self.cache[self.paths[i]].astype("float32") / 32767.0


class Collate:
    def __init__(self, fe, targets=None):
        self.fe, self.targets = fe, targets

    def __call__(self, items):
        import torch

        idx = [i for i, _ in items]
        feats = self.fe([a for _, a in items], sampling_rate=16000, return_tensors="pt",
                        padding=True, return_attention_mask=True)
        out = {"idx": idx, "input_features": feats["input_features"],
               "attention_mask": feats["attention_mask"]}
        if self.targets is not None:
            t = [self.targets[i] for i in idx]
            lab = torch.full((len(t), max(len(x) for x in t)), -100, dtype=torch.long)
            for k, x in enumerate(t):
                lab[k, : len(x)] = torch.tensor(x, dtype=torch.long)
            out["labels"] = lab
        return out


@app.function(image=image, gpu="H100", cpu=16.0, memory=131072, timeout=60 * 60 * 12,
              volumes={lib.DATA_MOUNT: data_vol.read_only(), lib.CKPT_MOUNT: ckpt_vol})
def train(recipe_id: str = "recipe_51b4b431", lr: float = 5e-5, max_steps: int = 6000,
          max_batch_seconds: float = 400.0, validate_every: int = 500, min_char_count: int = 50,
          seed: int = 20260930, final_mode: bool = False, tag: str = "") -> dict:
    import numpy as np
    import torch
    from transformers import SeamlessM4TFeatureExtractor, Wav2Vec2BertForCTC

    import train_omniasr_ctc as T

    torch.backends.cuda.matmul.allow_tf32 = True
    derived = Path(lib.DERIVED_ROOT) / recipe_id
    train_rows = lib.read_jsonl(derived / "train.jsonl")
    val_rows = lib.read_jsonl(derived / "val.jsonl")
    val_ids = {r["id"] for r in val_rows}
    leaked = sum(r["id"] in val_ids for r in train_rows)
    if leaked and not final_mode:
        raise RuntimeError(f"LEAKAGE: {leaked} val clips in train")
    lib.log(f"[data] {recipe_id}: train {len(train_rows)} val {len(val_rows)} "
            f"(val-in-train {leaked}, final_mode={final_mode})")

    # ---- targets = scorer-normalized text, cased; rare chars dropped (blog tip)
    texts = [T.make_target_text(r["text"], False, set()) for r in train_rows]
    counts = Counter(c for t in texts for c in t if c != " ")
    chars = sorted(c for c, n in counts.items() if n >= min_char_count)
    dropped = {c: n for c, n in counts.items() if n < min_char_count}
    vocab = {s: i for i, s in enumerate(SPECIALS)}
    for c in chars:
        vocab[c] = len(vocab)
    lib.log(f"[vocab] {len(vocab)} symbols; dropped rare chars {dropped}")
    targets, keep_rows, infeasible = [], [], 0
    for r, t in zip(train_rows, texts):
        ids = [vocab["|"] if c == " " else vocab[c] for c in t if c == " " or c in vocab]
        if not ids:
            continue
        # CTC feasibility: output frames are 40 ms (20 ms stacked fbank x adapter stride 2);
        # need >= len + repeated-symbol blanks. Infeasible rows give inf loss -> NaN (seen at
        # step ~100 of the first run).
        frames = int(r["duration"] / 0.04)
        need = len(ids) + sum(1 for a, b in zip(ids, ids[1:]) if a == b)
        if need > 0.9 * frames:
            infeasible += 1
            continue
        targets.append(ids)
        keep_rows.append(r)
    lib.log(f"[targets] kept {len(keep_rows)}, dropped {infeasible} CTC-infeasible rows")
    train_rows = keep_rows
    labels = ["", "<s>", "</s>", "<unk>", " "] + chars

    config = {"arch": "w2v-bert-2.0", "recipe_id": recipe_id, "lr": lr, "max_steps": max_steps,
              "max_batch_seconds": max_batch_seconds, "seed": seed, "final_mode": final_mode,
              "tag": tag, "vocab_size": len(vocab), "train_rows": len(train_rows)}
    run_id = lib.make_run_id(config)
    run_dir = Path(RUNS_ROOT) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    lib.write_json(run_dir / "config.json", {**config, "run_id": run_id, "model_card": "w2v-bert-2.0",
                                             "tokenizer_name": "own-char-vocab"})
    (run_dir / "labels.json").write_text(json.dumps(labels, ensure_ascii=False), encoding="utf-8")
    (run_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    lib.log(f"[run] {run_id} -> {run_dir}")

    # ---- audio (packs), features in DataLoader workers
    paths = [r["audio"] for r in train_rows] + [r["audio"] for r in val_rows]
    cache = T.preload_audio(paths, pack_key="")
    fe = SeamlessM4TFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0")
    durations = [float(r["duration"]) for r in train_rows]

    model = Wav2Vec2BertForCTC.from_pretrained(
        "facebook/w2v-bert-2.0", attention_dropout=0.0, hidden_dropout=0.0,
        feat_proj_dropout=0.0, final_dropout=0.0, mask_time_prob=0.0, layerdrop=0.0,
        ctc_loss_reduction="mean", ctc_zero_infinity=True, add_adapter=True, pad_token_id=0,
        vocab_size=len(vocab)).cuda()
    model.gradient_checkpointing_enable()
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.98), eps=1e-8,
                            weight_decay=0.0)
    warm = int(0.1 * max_steps)

    def lr_at(s):
        return lr * (s / warm if s < warm else max(0.02, (max_steps - s) / (max_steps - warm)))

    val_ds = Clips([r["audio"] for r in val_rows], cache)
    val_collate = Collate(fe)
    val_batches = T.length_batches([float(r["duration"]) for r in val_rows], 300.0, seed=0)

    @torch.no_grad()
    def val_logprobs():
        model.eval()
        out = {}
        for b in val_batches:
            batch = val_collate([val_ds[i] for i in b])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(batch["input_features"].cuda(),
                           attention_mask=batch["attention_mask"].cuda()).logits.float()
            lens = model._get_feat_extract_output_lengths(batch["attention_mask"].sum(-1)) \
                if hasattr(model, "_get_feat_extract_output_lengths") else None
            lp = torch.log_softmax(lg, -1).cpu().numpy()
            for k, i in enumerate(batch["idx"]):
                n = int(lens[k]) if lens is not None else lp.shape[1]
                out[val_rows[i]["id"]] = lp[k, :n]
        model.train()
        return out

    def greedy(lp):
        o, prev = [], None
        for t in lp.argmax(-1).tolist():
            if t != prev and t > 3:
                o.append(labels[t])
            prev = t
        return " ".join("".join(o).split())

    def validate(step):
        lps = val_logprobs()
        hyps = [greedy(lps[r["id"]]) for r in val_rows]
        b = lib.wer_breakdown(val_rows, hyps)
        rew = lib.reweighted_wer(b)["reweighted_wer"]
        lib.log(f"[val step {step}] reweighted {rew:.4f} "
                + " ".join(f"{k} {v['wer']:.4f}" for k, v in b["by_variety"].items()))
        import pandas as pd

        pd.DataFrame({"id": [r["id"] for r in val_rows], "variety": [r["variety"] for r in val_rows],
                      "reference": [r["text"] for r in val_rows], "hypothesis": hyps}).to_csv(
            run_dir / f"eval_predictions_{step}.csv", index=False)
        lib.append_jsonl(run_dir / "metrics.jsonl", {"step": step, "val_reweighted": rew,
                                                     "by_variety": {k: v["wer"] for k, v in b["by_variety"].items()}})
        return rew, lps

    ds = Clips([r["audio"] for r in train_rows], cache)
    collate = Collate(fe, targets)

    def stream():
        ep = 0
        while True:
            batches = T.length_batches(durations, max_batch_seconds, seed=seed + ep)
            loader = torch.utils.data.DataLoader(ds, batch_sampler=batches, num_workers=12,
                                                 collate_fn=collate, prefetch_factor=4)
            yield from loader
            ep += 1

    it = stream()
    best, avg_sum, avg_n = (9.9, -1), {}, 0
    t0 = lib.elapsed_seconds()
    for step in range(1, max_steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        batch = next(it)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(batch["input_features"].cuda(non_blocking=True),
                         attention_mask=batch["attention_mask"].cuda(non_blocking=True),
                         labels=batch["labels"].cuda(non_blocking=True)).loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        if not torch.isfinite(gn):  # never let one bad batch poison the weights
            opt.zero_grad(set_to_none=True)
            lib.log(f"[train] step {step}: non-finite grad norm, batch skipped")
            continue
        opt.step()
        if step % 50 == 0 or step == 1:
            lib.log(f"[train] step {step}/{max_steps} loss {float(loss):.4f} gnorm {float(gn):.2f} "
                    f"lr {lr_at(step):.2e} {lib.format_eta(step, max_steps, lib.elapsed_seconds() - t0)}")
        if step % validate_every == 0 or step == max_steps:
            rew, lps = validate(step)
            if rew < best[0]:
                best = (rew, step)
                model.save_pretrained(run_dir / "hf_best", safe_serialization=True)
                np.savez_compressed(run_dir / "val_logprobs_best.npz",
                                    **{k: v.astype(np.float16) for k, v in lps.items()})
                lib.log(f"[val] NEW BEST {rew:.4f} @ {step}")
            if step >= 0.5 * max_steps:
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if v.is_floating_point():
                            avg_sum[k] = avg_sum.get(k, 0) + v.detach().float().cpu()
                avg_n += 1
            ckpt_vol.commit()
    if avg_n >= 2:
        state = model.state_dict()
        model.load_state_dict({k: (avg_sum[k] / avg_n).to(v.dtype) if k in avg_sum else v
                               for k, v in state.items()})
        rew, lps = validate(max_steps + 1)
        model.save_pretrained(run_dir / "hf_avg", safe_serialization=True)
        np.savez_compressed(run_dir / "val_logprobs.npz",
                            **{k: v.astype(np.float16) for k, v in lps.items()})
        lib.log(f"[avg] {avg_n} checkpoints -> {rew:.4f} (best single {best[0]:.4f} @ {best[1]})")
    summary = {"run_id": run_id, "best": best, "avg_n": avg_n}
    lib.write_json(run_dir / "summary.json", summary)
    ckpt_vol.commit()
    return summary


@app.local_entrypoint()
def main(recipe_id: str = "recipe_51b4b431", lr: float = 5e-5, max_steps: int = 6000,
         max_batch_seconds: float = 400.0, final_mode: bool = False, tag: str = "",
         validate_every: int = 500) -> None:
    call = train.spawn(recipe_id=recipe_id, lr=lr, max_steps=max_steps,
                       max_batch_seconds=max_batch_seconds, final_mode=final_mode, tag=tag,
                       validate_every=validate_every)
    print(f"spawned {call.object_id}")
