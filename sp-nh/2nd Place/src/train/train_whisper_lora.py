"""Whisper LoRA fine-tuning on Modal (explicit training loop, best/ checkpoint selected on reweighted dev WER).

Source: competition code, originally `MODAL/train.py`; logic unchanged (comments scrubbed, paths adapted to this archive).

Stage 2/3 - LoRA fine-tune Whisper on the derived dataset.

Backend: `openai/whisper-large-v3-turbo` + LoRA (peft), which converts cleanly to
CTranslate2 for the submission (the S01 submission's asr.py already auto-loads a CT2
model from assets/faster_whisper/). `--model-id` swaps in full `large-v3` if needed.

This uses an explicit training loop rather than Seq2SeqTrainer. That's deliberate: the
Trainer + peft + `predict_with_generate` combination has several sharp edges (label_names,
gradient-checkpointing input grads, generate() delegation through the peft wrapper) and
`TrainingArguments` keyword names drift between transformers releases. Since we're going
straight to a real run with no smoke test, a loop we fully control is the safer bet.

Everything needed to trace a result back to its inputs is written next to the checkpoints:

    /ckpts/runs/<run_id>/
      config.json               # model, hyperparams, recipe id, code fingerprint, versions
      metrics.jsonl             # one line per eval: step, loss, val WER, per-variety WER
      best/                     # LoRA adapter with the lowest val WER
      last/                     # most recent adapter + training_state.pt (for resume)
      eval_predictions_<step>.csv

Run (later):
    modal run --detach src/train/train_whisper_lora.py                          # defaults
    modal run --detach src/train/train_whisper_lora.py --epochs 12 --lr 3e-4
    modal run --detach src/train/train_whisper_lora.py --resume-run <run_id>    # continue a run
"""

from __future__ import annotations

import os
import time as _time
from pathlib import Path

import modal

import pipeline_lib as lib

app = modal.App("nahuatl-train")

data_vol = modal.Volume.from_name(lib.DATA_VOLUME, create_if_missing=True)
ckpt_vol = modal.Volume.from_name(lib.CKPT_VOLUME, create_if_missing=True)

# transformers pinned to the version resolved inside the competition runtime (seen in the
# smoke-test log), so training-time and inference-time behaviour stay aligned.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .pip_install(
        # versions recorded by the shipped runs (configs/members/whisper_*/config.json)
        "torch==2.14.0",
        "transformers==4.57.6",
        "peft==0.21.1",  # wlv3 was trained with 0.20.0 (TRAINING.md)
        "accelerate==1.15.0",
        "librosa==1.0.0",
        "soundfile",
        "jiwer==4.0.0",
        "numpy",
        "pandas",
    )
    .add_local_python_source("pipeline_lib")
)

TRACKED_PACKAGES = ["torch", "transformers", "peft", "accelerate", "jiwer", "librosa"]


@app.function(
    image=image,
    gpu="A100-80GB",
    # Whisper's log-mel is computed on CPU in the dataloader, and the encoder always
    # consumes a full 30 s window regardless of clip length - so every batch means 16x
    # 480k-sample STFTs. Under-provisioning CPU here starves the GPU, which is the most
    # likely performance bottleneck in this pipeline.
    cpu=8.0,
    memory=32768,
    volumes={
        # read_only() is the modal 1.2.x API; with_mount_options() is newer and absent here
        lib.DATA_MOUNT: data_vol.read_only(),
        lib.CKPT_MOUNT: ckpt_vol,
    },
    timeout=60 * 60 * 8,
)
def train(config: dict) -> dict:
    # HF_HOME must be set before transformers is imported for the cache to land on the
    # Volume; cache_dir is also passed explicitly below as a belt-and-braces measure.
    os.environ.setdefault("HF_HOME", lib.HF_CACHE)
    Path(lib.HF_CACHE).mkdir(parents=True, exist_ok=True)

    import pandas as pd
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from torch.utils.data import DataLoader, Dataset
    from transformers import (
        WhisperForConditionalGeneration,
        WhisperProcessor,
        get_linear_schedule_with_warmup,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    derived = Path(lib.DERIVED_ROOT) / config["recipe_id"]
    if not (derived / "train.jsonl").exists():
        raise FileNotFoundError(
            f"derived dataset missing: {derived}. Run src/data/prepare_data.py first."
        )

    train_rows = lib.read_jsonl(derived / "train.jsonl")
    val_rows = lib.read_jsonl(derived / "val.jsonl")
    if config.get("max_train_samples"):
        train_rows = train_rows[: int(config["max_train_samples"])]
    if config.get("eval_max_samples"):
        val_rows = val_rows[: int(config["eval_max_samples"])]

    run_id = config.get("resume_run") or lib.make_run_id(config)
    run_dir = Path(lib.RUNS_ROOT) / run_id
    (run_dir / "best").mkdir(parents=True, exist_ok=True)
    (run_dir / "last").mkdir(parents=True, exist_ok=True)

    lib.log(f"[run] {run_id}")
    lib.log(f"[data] train={len(train_rows)} val={len(val_rows)} recipe={config['recipe_id']}")
    lib.log(f"[device] {device} "
            f"({torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'}) "
            f"cpu_count={os.cpu_count()}")
    train_hours = sum(r.get("duration", 0) for r in train_rows) / 3600
    lib.log(f"[data] train audio {train_hours:.2f} h; "
            f"model={config['model_id']}")

    # ---------------------------------------------------------------- model
    model_id = config["model_id"]
    processor = WhisperProcessor.from_pretrained(
        model_id, language="spanish", task="transcribe", cache_dir=lib.HF_CACHE
    )
    model = WhisperForConditionalGeneration.from_pretrained(model_id, cache_dir=lib.HF_CACHE)

    # Whisper defaults inject forced decoder ids that fight fine-tuning; clear them.
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.generation_config.forced_decoder_ids = None
    model.config.use_cache = False
    if float(config.get("mask_time_prob", 0.0)) > 0:
        # Whisper's built-in SpecAugment on log-mel inputs (training mode only)
        model.config.apply_spec_augment = True
        model.config.mask_time_prob = float(config["mask_time_prob"])
        model.config.mask_time_length = 10
        model.config.mask_feature_prob = float(config.get("mask_feature_prob", 0.0))
        model.config.mask_feature_length = 10

    if config.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable()
        # required so gradients reach LoRA adapters through checkpointed blocks
        model.enable_input_require_grads()

    lora_config = LoraConfig(
        r=int(config["lora_r"]),
        lora_alpha=int(config["lora_alpha"]),
        lora_dropout=float(config["lora_dropout"]),
        target_modules=list(config["lora_target_modules"]),
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    if config.get("resume_run") and (run_dir / "last" / "adapter_config.json").exists():
        lib.log(f"[resume] loading adapter from {run_dir / 'last'}")
        model = PeftModel.from_pretrained(
            model.get_base_model(), str(run_dir / "last"), is_trainable=True
        )
    model.to(device)

    # ---------------------------------------------------------------- data
    max_label_length = int(config.get("max_label_length", 448))

    class AsrDataset(Dataset):
        def __init__(self, rows: list[dict]) -> None:
            self.rows = rows

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, index: int) -> dict:
            row = self.rows[index]
            audio = lib.load_wav16(row["audio"])
            features = processor.feature_extractor(
                audio, sampling_rate=lib.TARGET_SR, return_tensors="np"
            ).input_features[0]
            labels = processor.tokenizer(
                row["text"], truncation=True, max_length=max_label_length
            ).input_ids
            return {"input_features": features, "labels": labels}

    decoder_start = model.get_base_model().config.decoder_start_token_id

    def collate(batch: list[dict]) -> dict:
        padded = processor.feature_extractor.pad(
            [{"input_features": item["input_features"]} for item in batch], return_tensors="pt"
        )
        labels_batch = processor.tokenizer.pad(
            [{"input_ids": item["labels"]} for item in batch], return_tensors="pt"
        )
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        # the tokenizer already prepends decoder_start; the model adds it again
        if (labels[:, 0] == decoder_start).all().item():
            labels = labels[:, 1:]
        padded["labels"] = labels
        return padded

    loader = DataLoader(
        AsrDataset(train_rows),
        batch_size=int(config["batch_size"]),
        shuffle=True,
        collate_fn=collate,
        num_workers=int(config.get("num_workers", 4)),
        drop_last=False,
        pin_memory=(device == "cuda"),
    )

    # ---------------------------------------------------------------- optim
    grad_accum = max(1, int(config.get("grad_accum", 1)))
    epochs = int(config["epochs"])
    steps_per_epoch = max(1, (len(loader) + grad_accum - 1) // grad_accum)
    total_steps = steps_per_epoch * epochs
    warmup = int(config.get("warmup_steps", max(20, int(0.05 * total_steps))))

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable, lr=float(config["lr"]), weight_decay=float(config.get("weight_decay", 0.0))
    )
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup, total_steps)

    eval_steps = int(config.get("eval_steps") or steps_per_epoch)
    lib.log(f"[schedule] {total_steps} steps ({steps_per_epoch}/epoch x {epochs}), "
            f"warmup={warmup}, eval every {eval_steps}")
    lib.log(f"[optim] lr={config['lr']} batch={config['batch_size']} accum={grad_accum} "
            f"trainable_tensors={len(trainable)}")

    # ---------------------------------------------------------------- snapshot
    snapshot = dict(config)
    snapshot.update(
        {
            "run_id": run_id,
            "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
            "n_train_rows": len(train_rows),
            "n_val_rows": len(val_rows),
            "total_steps": total_steps,
            "steps_per_epoch": steps_per_epoch,
            "warmup_steps": warmup,
            "eval_steps": eval_steps,
            "versions": lib.installed_versions(TRACKED_PACKAGES),
        }
    )
    lib.write_json(run_dir / "config.json", snapshot)
    ckpt_vol.commit()

    # ---------------------------------------------------------------- eval fn
    def run_eval(step: int) -> dict:
        lib.log(f"[eval] step {step}: generating {len(val_rows)} val transcripts...")
        eval_start = lib.elapsed_seconds()
        hypotheses = lib.transcribe_rows(
            model,
            processor,
            val_rows,
            device=device,
            batch_size=int(config.get("eval_batch_size", 8)),
            num_beams=int(config.get("eval_num_beams", 1)),
            max_new_tokens=int(config.get("eval_max_new_tokens", 220)),
        )
        breakdown = lib.wer_breakdown(val_rows, hypotheses)
        lib.log(f"[eval] step {step} took {lib.elapsed_seconds() - eval_start:.0f}s")
        print(lib.format_breakdown(breakdown), flush=True)
        # raw val WER over-weights nhi; the reweighted figure is the honest estimate
        print(lib.format_reweighted(breakdown, val_rows), flush=True)
        pd.DataFrame(
            {
                "id": [r["id"] for r in val_rows],
                "variety": [r.get("variety", "") for r in val_rows],
                "reference": [r["text"] for r in val_rows],
                "hypothesis": hypotheses,
            }
        ).to_csv(run_dir / f"eval_predictions_{step}.csv", index=False)
        return breakdown

    # ---------------------------------------------------------------- resume
    global_step = 0
    best_wer = float("inf")
    state_path = run_dir / "last" / "training_state.pt"
    if config.get("resume_run") and state_path.exists():
        state = torch.load(state_path, map_location="cpu")
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        global_step = int(state.get("global_step", 0))
        best_wer = float(state.get("best_wer", float("inf")))
        lib.log(f"[resume] step={global_step} best_wer={best_wer:.4f}")

    def save(tag: str) -> None:
        target = run_dir / tag
        target.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(target))  # adapter only - a few MB
        if tag == "last":
            torch.save(
                {
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "global_step": global_step,
                    "best_wer": best_wer,
                },
                target / "training_state.pt",
            )
        ckpt_vol.commit()

    # ---------------------------------------------------------------- train
    model.train()
    optimizer.zero_grad(set_to_none=True)
    running_loss, loss_count = 0.0, 0
    log_every = int(config.get("log_every", 25))

    # Instrumentation: `data_wait` is time blocked on the dataloader, `compute` is
    # forward+backward. A high data_wait share means the CPU-side log-mel extraction is
    # starving the GPU (the reason these containers request cpu=8.0).
    data_wait = 0.0
    compute_time = 0.0
    samples_seen = 0
    loop_start = lib.elapsed_seconds()
    logged_memory = False

    # BUGFIX (2026-09-20): `for epoch in range(epochs)` used to always run `epochs` FRESH
    # passes over the loader regardless of a resumed `global_step`, and the eval/stop
    # condition (`global_step == total_steps`) never re-fires once global_step exceeds
    # total_steps on a resume - so a resumed run with the same --epochs value that already
    # finished just kept training forever with the LR scheduler pinned at 0 (wasted compute,
    # zero training benefit). Fixed by breaking out as soon as global_step reaches
    # total_steps, and by computing epoch labels from the ABSOLUTE step count so log lines
    # are accurate across a resume rather than restarting from "epoch 1".
    epochs_already_done = global_step // steps_per_epoch
    for epoch in range(epochs_already_done, epochs):
        if global_step >= total_steps:
            break
        batch_ready = _time.monotonic()
        for batch_index, batch in enumerate(loader):
            if global_step >= total_steps:
                break
            data_wait += _time.monotonic() - batch_ready

            step_start = _time.monotonic()
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                loss = model(**batch).loss
            (loss / grad_accum).backward()
            running_loss += loss.item()
            loss_count += 1
            samples_seen += batch["labels"].shape[0]

            is_step = ((batch_index + 1) % grad_accum == 0) or (batch_index + 1 == len(loader))
            if is_step:
                torch.nn.utils.clip_grad_norm_(
                    trainable, float(config.get("max_grad_norm", 1.0))
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
            if device == "cuda":
                torch.cuda.synchronize()
            compute_time += _time.monotonic() - step_start

            if not logged_memory:  # after a real fwd+bwd, so it reflects peak usage
                lib.log(f"[mem] after first step: {lib.gpu_memory_summary()}")
                logged_memory = True

            if is_step and global_step % log_every == 0:
                mean_loss = running_loss / max(1, loss_count)
                spent = lib.elapsed_seconds() - loop_start
                total_instrumented = max(data_wait + compute_time, 1e-6)
                lib.log(
                    f"[step] {lib.format_eta(global_step, total_steps, spent)} "
                    f"| epoch {epoch + 1}/{epochs} loss={mean_loss:.4f} "
                    f"lr={scheduler.get_last_lr()[0]:.2e} "
                    f"| {samples_seen / max(spent, 1e-6):.1f} samp/s "
                    f"| data_wait={100 * data_wait / total_instrumented:.0f}%"
                )
                running_loss, loss_count = 0.0, 0

            batch_ready = _time.monotonic()

            # guard on is_step: with grad_accum>1 global_step is unchanged across
            # non-step batches, which would otherwise re-trigger eval repeatedly
            if is_step and (global_step % eval_steps == 0 or global_step == total_steps):
                breakdown = run_eval(global_step)
                reweighted = lib.reweighted_wer(breakdown).get("reweighted_wer")
                lib.append_jsonl(
                    run_dir / "metrics.jsonl",
                    {
                        "run_id": run_id,
                        "step": global_step,
                        "epoch": epoch + 1,
                        "train_loss": round(loss.item(), 5),
                        "val_wer": breakdown["overall"],
                        "val_wer_reweighted": reweighted,
                        "by_variety": {k: v["wer"] for k, v in breakdown["by_variety"].items()},
                    },
                )
                save("last")
                # Select the best checkpoint on the REWEIGHTED metric: raw val WER
                # over-weights nhi and would pick a checkpoint that flatters us.
                score = reweighted if reweighted is not None else breakdown["overall"]
                if score < best_wer:
                    best_wer = score
                    save("best")
                    lib.log(f"[best] new best reweighted WER = {best_wer:.4f} "
                            f"(raw {breakdown['overall']:.4f}, step {global_step})")

    save("last")
    summary = {"run_id": run_id, "best_val_wer": best_wer, "steps": global_step}
    lib.write_json(run_dir / "summary.json", summary)
    ckpt_vol.commit()
    print(f"\n[done] {summary}")
    return summary


@app.local_entrypoint()
def main(
    ortho_recipe: str = "A",
    dev_train_repeat: int = 3,
    azz_repeat: int = 20,
    nhw_repeat: int = 42,
    balanced: bool = True,
    model_id: str = "openai/whisper-large-v3-turbo",
    epochs: int = 3,
    batch_size: int = 16,
    grad_accum: int = 1,
    lr: float = 5e-4,
    lora_r: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.05,
    eval_steps: int = 0,
    eval_batch_size: int = 8,
    eval_num_beams: int = 1,
    max_train_samples: int = 0,
    resume_run: str = "",
    heldout_azz_speaker: str = "",
    augment_repeats: bool = False,
    crossvar_max_rows: int = 0,
    extra_sources: str = "",
    recipe_id: str = "",
    lora_targets: str = "q_proj,k_proj,v_proj,out_proj,fc1,fc2",
    weight_decay: float = 0.0,
    tag: str = "",
    mask_time_prob: float = 0.0,
    mask_feature_prob: float = 0.0,
) -> None:
    # The recipe id must match what prepare_data.py produced - same flags, same defaults.
    # `epochs` default changed 10 -> 3: run 1 (metrics.jsonl) showed val WER never beats
    # epoch 2 across 8 further epochs while train loss drops 44x - clear overfitting past
    # that point. See the project notes.
    per_variety = {"azz": azz_repeat, "nhw": nhw_repeat} if balanced else {}
    heldout = {"azz": heldout_azz_speaker} if heldout_azz_speaker else {}
    recipe = lib.DataRecipe(
        ortho_recipe=ortho_recipe,
        dev_train_repeat=dev_train_repeat,
        dev_train_repeat_per_variety=per_variety,
        heldout_speaker=heldout,
        augment_repeats=augment_repeats,
        crossvar_max_rows=crossvar_max_rows,
        extra_sources=lib.parse_extra_sources(extra_sources),
    )

    # --recipe-id: train on an EXISTING derived recipe (e.g. an omniASR one) instead of the
    # recipe the flags above would produce. The trainer's own val split = that recipe's val.
    config = {
        "recipe_id": recipe_id or recipe.recipe_id,
        "recipe": {"existing_recipe_id": recipe_id} if recipe_id else recipe.to_dict(),
        "tag": tag,
        "model_id": model_id,
        "epochs": epochs,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "lr": lr,
        "weight_decay": weight_decay,
        "mask_time_prob": mask_time_prob,
        "mask_feature_prob": mask_feature_prob,
        "max_grad_norm": 1.0,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "lora_target_modules": [m for m in lora_targets.split(",") if m],
        "gradient_checkpointing": True,
        "max_label_length": 448,
        "eval_steps": eval_steps or None,
        "eval_batch_size": eval_batch_size,
        "eval_num_beams": eval_num_beams,
        "eval_max_new_tokens": 220,
        "max_train_samples": max_train_samples or None,
        "eval_max_samples": None,
        "num_workers": 4,
        "log_every": 25,
        "resume_run": resume_run or None,
        # provenance: computed locally, since the container only receives the entrypoint
        # plus added modules (and this repo has no git history to read)
        "code_fingerprint": lib.code_fingerprint(Path(__file__).parent),
        "git_sha": lib.git_sha(Path(__file__).parent.parent),
    }
    print(f"recipe_id      = {config['recipe_id']}")
    print(f"code_fingerprint = {config['code_fingerprint']}  git = {config['git_sha']}")
    # spawn(), NOT remote(): per Modal's own docs (docs/guide/function-invocation-methods),
    # a synchronous .remote() call is "cancelled within two minutes after the caller hangs
    # up" - this is true EVEN WITH --detach, since --detach only protects the App from
    # teardown, not the specific input/call made via .remote(). This is almost certainly
    # what killed several training runs mid-epoch this session after local network drops,
    # not a generic flakiness issue. spawn() is fire-and-forget and explicitly documented
    # to keep running if the calling process exits. See the project notes.
    call = train.spawn(config)
    print(f"spawned function_call_id = {call.object_id}")
    print("This process can now exit safely - the run continues on Modal regardless.")
    print(f"Poll progress via: modal volume ls {lib.CKPT_VOLUME} runs/<run_id>")
    print("Or fetch the final result later with:")
    print(f"  python -c \"import modal; fc = modal.FunctionCall.from_id('{call.object_id}'); "
          f"print(fc.get())\"")
