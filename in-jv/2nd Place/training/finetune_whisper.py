"""Fine-tune Whisper on utterance manifests (full fine-tune or LoRA).

Manifests are TSV files with a clip column (`clip`, `path`, or
`audio_filename`; resolved against --clips-root if relative) and a text
column (`text`, `transcript`, or `sentence`) — the format written by
scripts/prepare_jember.py. Multiple manifests may be passed with their own
roots (--clips-root is matched positionally, last value reused).

Examples:
  # Full fine-tune of large-v3 on Jember segments
  python training/finetune_whisper.py \
      --manifest work/jember_clips/manifest.tsv --clips-root work/jember_clips/clips \
      --eval-manifest work/dev_manifest.tsv --eval-clips-root /path/to/indonesian_dev/clips \
      --model-id openai/whisper-large-v3 --language indonesian \
      --output-dir work/ft-large-v3-jember

  # LoRA variant (fits in ~24 GB)
  ... --lora --lora-r 32 --batch-size 4 --grad-accum 8

This Source Code Form is subject to the terms of the Mozilla Public
License, v. 2.0. If a copy of the MPL was not distributed with this file,
You can obtain one at https://mozilla.org/MPL/2.0/.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset

from text_norm import compute_wer, fold_diacritics, normalize_text


def read_manifest(path: Path, clips_root: Path | None) -> list[tuple[Path, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        fields = reader.fieldnames or []
        clip_col = next((c for c in ("clip", "path", "audio_filename", "file")
                         if c in fields), None)
        text_col = next((c for c in ("text", "transcript", "sentence")
                         if c in fields), None)
        if not clip_col or not text_col:
            raise SystemExit(f"{path}: need clip+text columns, found {fields}")
        rows = []
        for r in reader:
            clip = Path(r[clip_col])
            if not clip.is_absolute() and clips_root is not None:
                clip = clips_root / clip
            text = (r[text_col] or "").strip()
            if text:
                rows.append((clip, text))
    return rows


class SpeechDataset(Dataset):
    """Loads audio lazily; features/labels computed per item."""

    def __init__(self, rows, processor, max_duration: float,
                 normalize_targets: bool, fold_targets: bool = False,
                 speed_perturb: bool = False, noise_prob: float = 0.0,
                 noise_snr_db: float = 20.0,
                 allow_truncation: bool = False, log=print):
        import librosa  # local import: heavy
        import soundfile as sf

        self._librosa = librosa
        self.processor = processor
        self.max_samples = int(max_duration * 16000)
        self.normalize_targets = normalize_targets
        self.fold_targets = fold_targets
        # Tier-2 augmentation (v18 E). Kaldi-style speed perturbation resamples
        # the waveform by a factor in {0.9, 1.0, 1.1} (pitch changes with it);
        # noise is additive white Gaussian at a random SNR in
        # [noise_snr_db, noise_snr_db + 10] dB with probability noise_prob.
        # No external noise corpus is used. Both are OFF unless requested.
        self.speed_perturb = speed_perturb
        self.noise_prob = noise_prob
        self.noise_snr_db = noise_snr_db
        self.allow_truncation = allow_truncation

        # D49 fix: previously audio was sliced to max_duration while the FULL
        # transcript stayed as the label, so any row longer than the feature
        # window taught the model to emit words absent from the audio. Dev
        # clips have median 26.2 s and reach 40 s, so this silently
        # corrupted every dev-inclusive run and every in-training dev eval.
        # Rows over max_duration are now DROPPED (header-only scan, fast),
        # with the count logged. --allow-truncation restores the old
        # behaviour loudly, for reproducing historical runs only.
        kept, dropped, dropped_sec = [], 0, 0.0
        for path, text in rows:
            try:
                info = sf.info(str(path))
                dur = info.frames / float(info.samplerate)
            except Exception:
                dur = None  # unreadable header: let __getitem__ surface it
            if dur is not None and dur > max_duration:
                if allow_truncation:
                    kept.append((path, text))
                else:
                    dropped += 1
                    dropped_sec += dur - max_duration
                    continue
            else:
                kept.append((path, text))
        # D151: labels longer than Whisper's decoder window (448 positions,
        # minus the prompt tokens) index past the position embeddings and
        # kill the run with a device-side assert half-way through an epoch
        # (10 looping pseudo-labels in the lane K tier did exactly that).
        # Drop them here with the count logged.
        max_label = 440
        kept2, too_long = [], 0
        for path, text in kept:
            if len(processor.tokenizer(text).input_ids) > max_label:
                too_long += 1
                continue
            kept2.append((path, text))
        if too_long:
            log(f"SpeechDataset: DROPPED {too_long} rows with labels over "
                f"{max_label} tokens (decoder window; looping labels).")
        kept = kept2
        self.rows = kept
        if dropped:
            log(f"SpeechDataset: DROPPED {dropped} rows longer than "
                f"{max_duration:.0f}s ({dropped_sec/60:.1f} min of audio "
                f"beyond the window). Pass --allow-truncation to keep them "
                f"(labels will then not match the audio).")
        elif allow_truncation:
            log("SpeechDataset: --allow-truncation set; rows over the window "
                "are kept with MISMATCHED labels (historical-repro only).")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, text = self.rows[index]
        audio, _ = self._librosa.load(str(path), sr=16000, mono=True)
        if self.speed_perturb:
            import random as _r
            f = _r.choice((0.9, 1.0, 1.1))
            if f != 1.0:
                stretched = self._librosa.resample(
                    audio, orig_sr=16000, target_sr=int(round(16000 / f)))
                if len(stretched) <= self.max_samples:   # keep label in-window
                    audio = stretched
        if self.noise_prob > 0:
            import random as _r
            import numpy as _np
            if _r.random() < self.noise_prob:
                snr = self.noise_snr_db + 10 * _r.random()
                sig_p = float(_np.mean(audio ** 2)) + 1e-12
                noise = _np.random.randn(len(audio)).astype(audio.dtype)
                noise *= _np.sqrt(sig_p / (10 ** (snr / 10)))
                audio = audio + noise
        if len(audio) > self.max_samples:
            if not self.allow_truncation:
                raise ValueError(
                    f"{path}: {len(audio)/16000:.1f}s exceeds the "
                    f"{self.max_samples/16000:.0f}s window but survived the "
                    f"duration filter (header/decoded length disagree). "
                    f"Refusing to train on a mismatched label.")
            audio = audio[: self.max_samples]
        features = self.processor.feature_extractor(
            audio, sampling_rate=16000, return_tensors="pt"
        ).input_features[0]
        if self.normalize_targets:
            text = normalize_text(text).strip()
        if self.fold_targets:
            text = fold_diacritics(text)
        labels = self.processor.tokenizer(text).input_ids
        return {"input_features": features, "labels": labels}


@dataclass
class Collator:
    processor: object
    decoder_start_token_id: int = 50258

    def __call__(self, batch):
        input_features = torch.stack([item["input_features"] for item in batch])
        label_features = [{"input_ids": item["labels"]} for item in batch]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )
        # Strip leading BOS if the tokenizer already prepended it (re-added by the model)
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]
        # Supply decoder_input_ids explicitly. With --label-smoothing the HF
        # Trainer pops `labels` and computes the loss itself, so the model
        # would otherwise receive no decoder inputs (Whisper builds them
        # from labels only when labels are present). Shifting here is what
        # the model does internally, so the default path is unchanged.
        from transformers.models.whisper.modeling_whisper import shift_tokens_right
        dec = shift_tokens_right(labels, self.processor.tokenizer.pad_token_id,
                                 self.decoder_start_token_id)
        return {"input_features": input_features, "labels": labels,
                "decoder_input_ids": dec}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--manifest", type=Path, nargs="+", required=True)
    parser.add_argument("--clips-root", type=Path, nargs="*", default=[])
    parser.add_argument("--eval-manifest", type=Path, default=None)
    parser.add_argument("--eval-clips-root", type=Path, default=None)
    parser.add_argument("--model-id", default="openai/whisper-large-v3")
    parser.add_argument("--language", default="indonesian",
                        help="Whisper language name pinned for train+inference "
                             "(code-switch best practice: ONE fixed token)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--max-duration", type=float, default=30.0)
    parser.add_argument("--allow-truncation", action="store_true",
                        help="Keep rows longer than --max-duration and slice "
                             "the audio (labels will NOT match). Only for "
                             "reproducing pre-D49 runs.")
    parser.add_argument("--eval-steps", type=int, default=250)
    parser.add_argument("--freeze-encoder", action="store_true")
    parser.add_argument("--no-spec-augment", action="store_true")
    parser.add_argument("--no-normalize-targets", action="store_true",
                        help="Keep raw transcripts as targets (default applies "
                             "the scorer normalization)")
    parser.add_argument("--fold-diacritics", action="store_true",
                        help="Strip diacritics from targets (align Jember "
                             "orthography with dev references — decide from "
                             "text_stats.py output)")
    parser.add_argument("--lora", action="store_true")
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-targets", default="q_proj,v_proj")
    parser.add_argument("--max-target-chars", type=int, default=800,
                        help="Drop train rows with longer transcripts (corrupt "
                             "rows crash on the 448-token label limit)")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--precision", choices=["bf16", "fp16"], default="bf16",
                        help="mixed-precision mode; fp16 for GPUs without bf16 (V100)")
    parser.add_argument("--save-total-limit", type=int, default=2,
                        help="checkpoints retained; raise if you intend "
                             "to average checkpoints later")
    parser.add_argument("--resume", action="store_true")
    # ---- Tier-2 levers (v18): all OFF by default ------------------------
    parser.add_argument("--speed-perturb", action="store_true",
                        help="E: random speed factor in {0.9,1.0,1.1} per item")
    parser.add_argument("--noise-prob", type=float, default=0.0,
                        help="E: probability of additive white noise per item")
    parser.add_argument("--noise-snr-db", type=float, default=20.0,
                        help="E: lower edge of the random SNR range (dB)")
    parser.add_argument("--llrd", type=float, default=None,
                        help="G: layer-wise LR decay factor (e.g. 0.9): the "
                             "top layer keeps --lr, each layer below is "
                             "multiplied by this factor once more")
    parser.add_argument("--kl-alpha", type=float, default=0.0,
                        help="Lane Q3 (D76): loss = (1-a)*CE + a*KL(frozen teacher || student) on label "
                             "tokens, a = kl_alpha*(1+cos(pi*t/T))/2 annealed to 0. 0 = off.")
    parser.add_argument("--label-smoothing", type=float, default=0.0,
                        help="H: label smoothing factor (e.g. 0.1)")
    args = parser.parse_args()

    from transformers import (
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        WhisperForConditionalGeneration,
        WhisperProcessor,
    )

    processor = WhisperProcessor.from_pretrained(args.model_id)
    processor.tokenizer.set_prefix_tokens(language=args.language, task="transcribe")

    model = WhisperForConditionalGeneration.from_pretrained(args.model_id)
    kl_teacher = None
    if args.kl_alpha > 0:
        import torch as _torch
        kl_teacher = WhisperForConditionalGeneration.from_pretrained(args.model_id, dtype=_torch.float16).eval()
        for _p in kl_teacher.parameters():
            _p.requires_grad_(False)
        if _torch.cuda.is_available():
            kl_teacher = kl_teacher.to("cuda")
        print(f"KL regulariser on: alpha0={args.kl_alpha} (cosine -> 0), frozen fp16 teacher = {args.model_id}", flush=True)
    model.generation_config.language = args.language
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.config.use_cache = False
    if not args.no_spec_augment:
        model.config.apply_spec_augment = True
        model.config.mask_time_prob = 0.05
        model.config.mask_feature_prob = 0.05
    if args.freeze_encoder:
        for p in model.model.encoder.parameters():
            p.requires_grad = False

    if args.lora:
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(model, LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=args.lora_targets.split(","),
            bias="none",
        ))
        model.print_trainable_parameters()

    normalize_targets = not args.no_normalize_targets
    roots = list(args.clips_root)
    train_rows = []
    for i, manifest in enumerate(args.manifest):
        root = roots[min(i, len(roots) - 1)] if roots else None
        train_rows.extend(read_manifest(manifest, root))
    oversized = sum(1 for _, t in train_rows if len(t) > args.max_target_chars)
    if oversized:
        train_rows = [(p, t) for p, t in train_rows
                      if len(t) <= args.max_target_chars]
        print(f"Dropped {oversized} rows over --max-target-chars")
    print(f"Train utterances: {len(train_rows)}")
    train_dataset = SpeechDataset(train_rows, processor, args.max_duration,
                                  normalize_targets, args.fold_diacritics,
                                  speed_perturb=args.speed_perturb,
                                  noise_prob=args.noise_prob,
                                  noise_snr_db=args.noise_snr_db,
                                  allow_truncation=args.allow_truncation)

    eval_dataset = None
    if args.eval_manifest:
        eval_rows = read_manifest(args.eval_manifest, args.eval_clips_root)
        print(f"Eval utterances: {len(eval_rows)}")
        eval_dataset = SpeechDataset(eval_rows, processor, args.max_duration,
                                     normalize_targets,
                                     allow_truncation=args.allow_truncation)

    # WER-during-training only for full fine-tunes; peft + generate is
    # fragile, so LoRA runs report loss and get WER via scripts/eval_dev.py.
    use_generate_eval = eval_dataset is not None and not args.lora

    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        hyps = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        refs = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        return {"wer": compute_wer(refs, hyps)}

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_steps=args.warmup_steps,
        num_train_epochs=args.epochs,
        bf16=torch.cuda.is_available() and args.precision == "bf16",
        fp16=torch.cuda.is_available() and args.precision == "fp16",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="steps" if eval_dataset is not None else "no",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        save_total_limit=args.save_total_limit,
        logging_steps=25,
        predict_with_generate=use_generate_eval,
        generation_max_length=225,
        load_best_model_at_end=eval_dataset is not None,
        metric_for_best_model="wer" if use_generate_eval else "loss",
        greater_is_better=False,
        dataloader_num_workers=args.num_workers,
        remove_unused_columns=False,
        label_names=["labels"],
        seed=args.seed,
        report_to=["tensorboard"],
        label_smoothing_factor=args.label_smoothing,
    )

    class LLRDTrainer(Seq2SeqTrainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            if kl_teacher is None:
                return super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
            import math as _m, torch as _t, torch.nn.functional as _F
            labels = inputs["labels"]
            outputs = model(**inputs)
            ce = outputs.loss
            with _t.no_grad():
                t_out = kl_teacher(input_features=inputs["input_features"].to(kl_teacher.dtype),
                                   decoder_input_ids=inputs["decoder_input_ids"])
            mask = labels != -100
            s_log = _F.log_softmax(outputs.logits[mask].float(), -1); t_log = _F.log_softmax(t_out.logits[mask].float(), -1)
            kl = _F.kl_div(s_log, t_log, log_target=True, reduction="batchmean")
            T = max(1, self.state.max_steps); a = args.kl_alpha * 0.5 * (1 + _m.cos(_m.pi * min(1.0, self.state.global_step / T)))
            loss = (1 - a) * ce + a * kl
            if self.state.global_step % 50 == 0 and self.state.global_step > 0 and not getattr(self, "_kl_logged_step", None) == self.state.global_step:
                self._kl_logged_step = self.state.global_step
                print(f"KL step {self.state.global_step}/{T}: ce {float(ce):.4f} kl {float(kl):.4f} alpha {a:.3f}", flush=True)
            return (loss, outputs) if return_outputs else loss

        """Layer-wise LR decay (v18 G): Whisper encoder/decoder layers are
        indexed bottom->top; the top layer of each stack keeps the base LR
        and every layer below it is scaled by `llrd` once more, embeddings
        and the conv front-end by one extra step. D50-a's durable fact is
        that the lower ~15 encoder layers barely move under full FT, so
        0.9^31 ~= 0.04x at the bottom concentrates the update where it
        happens anyway. Weight-decay grouping follows the parent class."""

        def create_optimizer(self):
            if getattr(args, "llrd", None) is None:
                return super().create_optimizer()
            import re as _re
            from transformers.trainer_pt_utils import get_parameter_names
            from torch.nn import LayerNorm
            decay_names = {n for n in get_parameter_names(self.model, [LayerNorm])
                           if "bias" not in n}
            groups = {}
            n_enc = len(self.model.model.encoder.layers)
            n_dec = len(self.model.model.decoder.layers)
            for name, p in self.model.named_parameters():
                if not p.requires_grad:
                    continue
                m = _re.search(r"model\.(encoder|decoder)\.layers\.(\d+)\.", name)
                if m:
                    n_layers = n_enc if m.group(1) == "encoder" else n_dec
                    depth = n_layers - 1 - int(m.group(2))
                else:
                    depth = (n_enc if ".encoder." in name else n_dec)
                scale = args.llrd ** depth
                wd = self.args.weight_decay if name in decay_names else 0.0
                groups.setdefault((scale, wd), []).append(p)
            param_groups = [{"params": ps, "lr": self.args.learning_rate * sc,
                             "weight_decay": wd} for (sc, wd), ps in groups.items()]
            cls, kw = Seq2SeqTrainer.get_optimizer_cls_and_kwargs(self.args, self.model)
            kw.pop("lr", None)
            self.optimizer = cls(param_groups, lr=self.args.learning_rate, **kw)
            print(f"LLRD {args.llrd}: {len(param_groups)} param groups; "
                  f"lr range {min(g['lr'] for g in param_groups):.2e}"
                  f"..{max(g['lr'] for g in param_groups):.2e}")
            return self.optimizer

    trainer = LLRDTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=Collator(processor, model.config.decoder_start_token_id),
        compute_metrics=compute_metrics if use_generate_eval else None,
    )
    trainer.train(resume_from_checkpoint=args.resume or None)

    final_dir = args.output_dir / "final"
    if args.lora:
        merged = model.merge_and_unload()
        merged.save_pretrained(final_dir)
    else:
        trainer.save_model(str(final_dir))
    processor.save_pretrained(final_dir)
    print(f"Saved final model to {final_dir} "
          f"(evaluate with scripts/eval_dev.py --model {final_dir})")


if __name__ == "__main__":
    main()
