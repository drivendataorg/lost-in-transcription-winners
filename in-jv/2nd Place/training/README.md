# training/

Two files: the trainer and the text normaliser it imports. Both are exactly the files that trained our models; their checksums are recorded in `pipelines/stage1_curriculum/frozen_data.json` (`trainer_sha256` and `normalizer_sha256`), so you can confirm that what you are reading is what ran:

| File | sha256 |
|---|---|
| `finetune_whisper.py` | `8ef0f20e430330569875bac587d45207b3e9b98d28b23c478ffccf48b313c30e` |
| `text_norm.py` | `63d72c55b987861d09b028ba164d92c2c65f6c366aff7b418a5f1db568791e3b` |

The two files are unmodified, and this walkthrough describes them.

## `finetune_whisper.py` — the trainer

A thin wrapper around the Hugging Face `Seq2SeqTrainer`. One call trains one stage for one seed:

```bash
python training/finetune_whisper.py --manifest <one or more TSVs> --model-id <model dir or hub id> \
    --language javanese --fold-diacritics --epochs 1 --lr 1e-5 --batch-size 8 --grad-accum 4 \
    --label-smoothing 0.1 --seed 23 --output-dir <dir>
```

What happens, in order:

1. **Read the manifests** (`read_manifest`). Each is a TSV with a clip column (`clip`, `path`, `audio_filename` or `file`) and a text column (`text`, `transcript` or `sentence`). Relative clip paths are resolved against `--clips-root`. Passing a manifest several times repeats its rows, which is how "Jember ×3" is expressed.
2. **Filter the rows.** Transcripts longer than `--max-target-chars` (800) are dropped first. `SpeechDataset` then drops clips longer than `--max-duration` (30 s, read from the audio header) and labels longer than 440 tokens, and prints how many it dropped. These are the "rows → kept" figures in the main README.
3. **Build each example** (`SpeechDataset.__getitem__`). Audio is loaded at 16 kHz mono and turned into log-mel features. The transcript passes through `normalize_text` (the scorer's normalisation) and, with `--fold-diacritics`, through `fold_diacritics`, and is then tokenised.
4. **Batch** (`Collator`). Pads the labels, masks the padding with −100 and builds the decoder inputs by shifting the labels right.
5. **Train.** Mixed precision (`--precision bf16` by default), gradient checkpointing, SpecAugment on (time and feature mask probability 0.05, unless `--no-spec-augment`), 200 warm-up steps by default, loss logged every 25 steps to TensorBoard. A checkpoint is written every `--eval-steps` steps and once more at the last step; `--save-total-limit` caps how many are kept.
6. **Save.** The final model (FP32) and the processor go to `<output-dir>/final`.

The settings behind this submission:

| Flag | Value | Note |
|---|---|---|
| `--language` | `javanese` | one fixed language token for training and inference |
| `--fold-diacritics` | on | folds ê/è/ě → e, ḍ → d, ṭ → t and curly quotes → straight; keeps é |
| `--epochs` | 1 | each stage is a single pass |
| `--lr` | 1e-5 | |
| `--batch-size` × `--grad-accum` | 8 × 4 | 32 clips per update |
| `--label-smoothing` | 0.1 | |
| `--warmup-steps` | 200 (20 for stage 1b) | |
| `--eval-steps` | 1000000 in stages 1b and 2 | larger than any run, so no intermediate checkpoints: only the end-of-training checkpoint and the final model are written. Stage 1 kept the default of 250, and its runner skipped every checkpoint write (`--suppress-intermediate-checkpoints` in `pipelines/stage1_curriculum/native_entry.py`), so stage 1 saved the final model only |
| `--save-total-limit`, `--num-workers` | 1, 8 | |

The file also carries options from earlier experiments that are off by default and were not used here: LoRA, speed perturbation, additive noise, layer-wise learning-rate decay, a KL term against a frozen teacher, and encoder freezing.

Two reading notes:

- Short tags in the comments such as `D49` or `v18` are our own change identifiers; the comments around them explain each change.
- The collator's check on the first label token (line 190) compares it with `bos_token_id` (50257); Whisper's decoder-start token is 50258, so the start-of-transcript token stays in the labels. Every model in this package was trained this way, so keep the line as it is to match our weights.

## `text_norm.py` — text normalisation

- `normalize_text(text)` re-implements the normaliser of the organizers' `score.py`: it removes bracketed tags and `(???)`, lower-cases sentence-initial letters, strips the punctuation the scorer ignores and collapses spaces. Training targets pass through it so the model learns to emit text in the form the scorer compares.
- `fold_diacritics(text)` maps Jember's orthography onto the development references' conventions (the table above). It is applied to training targets only.
- `compute_wer(references, hypotheses)` is corpus-level WER (via `jiwer`) after normalisation.
