# Training the S11 models from raw data

This is the full path from raw data to the 20.8 GB bundle that scored 0.3161 on the private
leaderboard. **Verification does not need it.** Inference uses the released weights (see
README.md). Each command uses the flags of the shipped run, taken from its frozen
`config.json` (copied into `configs/`).

All heavy steps run as [Modal](https://modal.com) apps. Each `src/**/*.py` app defines its own
container image (Python version, pinned packages, GPU type) at the top of the file. Nothing
here needs a local GPU.

## 0. One-time setup

```bash
pip install -r requirements-train.txt       # modal==1.2.4
modal token new                              # log in to your Modal workspace
modal volume create nahuatl-data             # raw + derived data (OpenSLR 92 alone is ~80 GB as FLAC)
modal volume create nahuatl-ckpts            # runs, exports, LMs, cached base models
modal secret create MDC_API_KEY MDC_API_KEY=<your Mozilla Data Collective API key>
chmod +x scripts/modal_run.sh
```

The MDC datasets in step 1 download only after their terms have been accepted on the MDC
website, per dataset, by the account that owns the API key; otherwise `ingest_*` stops with a
`PermissionError` naming the dataset page.

Run every command from the archive root through `scripts/modal_run.sh`. It sets
`PYTHONPATH=src/data:src/train`, which the apps need to import `pipeline_lib`, `trs_lib` and
`train_omniasr_ctc`. `--detach` keeps a job running if your terminal disconnects. Training
entrypoints `spawn()` the job and return immediately; follow it with `modal app logs <app-id>`.

Volume layout used by the code (constants in `src/data/pipeline_lib.py`):

```
nahuatl-data  (/data)    nahuatl_dev/  tetelancingo_nahuatl/  zacatlan_asr/  zongolica_asr/
                         pugh_daily_expr/  openslr92/  openslr92_asr/  huasteca_trs/
                         huasteca_audio16k/  huasteca_asr/  derived/<recipe_id>/
nahuatl-ckpts (/ckpts)   omniasr_runs/<run>/  runs/<run>/  hf_exports/<run>@avg/
                         kenlm_r2/<lm>/  submission_assets/<tag>/  fairseq2_home/  hf_cache/
```

## 1. Raw data → `nahuatl-data`

| # | Dataset | Command | Result on the volume |
|---|---|---|---|
| 1a | Competition dev set + Tetelancingo (MDC) | `scripts/modal_run.sh src/data/ingest_data.py` | `nahuatl_dev/` (337 clips), `tetelancingo_nahuatl/` (2,681 clips) |
| 1b | Zacatlán-Tepetzintla ASR, Tequila-Zongolica ASR, Daily Expressions (MDC) | `scripts/modal_run.sh src/data/ingest_amith_corpora.py --only zacatlan_asr,zongolica_asr,pugh_daily_expr` | `zacatlan_asr/` (train/dev/test.tsv + FLAC), `zongolica_asr/`, `pugh_daily_expr/daily_expressions_highland_puebla_nahuatl.tsv` |
| 1c | OpenSLR 92 transcripts | `scripts/modal_run.sh src/data/ingest_openslr92.py::manifest` | `openslr92/manifest/` (954 `.trs`) |
| 1d | OpenSLR 92 audio (78.6 GiB stream, ~25 min) | `scripts/modal_run.sh --detach src/data/ingest_openslr92.py::audio` | `openslr92/audio16k/*.flac` (957 recordings) |
| 1e | OpenSLR 92 clip set | `scripts/modal_run.sh --detach src/data/build_openslr92_asr.py` | `openslr92_asr/train.tsv` + clips (158,594 segments, 220 h) + `pack_index.json` |
| 1f | Western Huasteca transcripts (**manual**, MDC) | download the Western Huasteca transcripts from MDC, then `modal volume put nahuatl-data <folder with the 63 .trs/.eaf files> huasteca_trs` (files must sit directly in `huasteca_trs/`) | `huasteca_trs/` (62 `.trs` + 1 `.eaf`) |
| 1g | Western Huasteca audio (owner's distribution zip, HTTP Range, ~25 min) | `scripts/modal_run.sh src/data/ingest_huasteca.py::probe` then `scripts/modal_run.sh --detach src/data/ingest_huasteca.py` | `huasteca_audio16k/` (67 recordings, 33.8 h) |
| 1h | Western Huasteca clip set (transcript-to-recording alignment) | `scripts/modal_run.sh src/data/build_huasteca_asr.py` (diagnose), then `... --cut` | `huasteca_asr/train.tsv` + clips (9,152 clips, 17.7 h, 53 speakers) |
| 1i | Zacatlán revised transcripts (**manual + local**) | see below | `zacatlan_asr/transcription_overlay_2026-08-14.tsv` (1,953 rows) |

Step 1i runs locally (standard library only). Put the owner's 55 revised `.trs` files (edition
2026-08-14) in `data/zacatlan_trs_updated_2026-08-14/`, then:

```bash
mkdir -p data/zacatlan_asr
for s in train dev test; do modal volume get nahuatl-data zacatlan_asr/$s.tsv data/zacatlan_asr/; done
python src/data/build_zacatlan_overlay.py
modal volume put nahuatl-data data/zacatlan_asr/transcription_overlay_2026-08-14.tsv \
    zacatlan_asr/transcription_overlay_2026-08-14.tsv
```

`pipeline_lib.EXTRA_SOURCES["zacatlan_asr"]` applies the overlay automatically. If the overlay file
is missing, the `zacatlan_asr` source falls back to the corpus's own (February 2026) transcripts and
logs a warning; the recipe id stays the same, so check the log before training.
`zacatlan_asr_mdc` is the same clips with the public February 2026 text, used by the MDC-only
member p3m.

MDC serves the current version of each dataset, and versions change. The shipped recipes saw
9,282 Zacatlán-Tepetzintla ASR rows and 9,912 Tequila-Zongolica ASR rows (`stats` in
`configs/recipes/*/diagnostics.txt`); on 2026-11-16 MDC served 9,317 and 9,752. Recipe ids hash
the definition, not the rows, so a rebuild keeps the same ids with slightly different rows.

The Western Huasteca transcripts (step 1f) are on MDC. The Western Huasteca audio (step 1g) comes
from the corpus owner's distribution zip (URL in `src/data/ingest_huasteca.py`). The revised
Zacatlán transcripts (step 1i) were distributed to challenge participants by the corpus owner,
Jonathan D. Amith.

All transcript text is re-spelled into the scoring orthography (k/s/u/j, ts) while the recipes
are built:
- `pipeline_lib.to_competition_orthography` (recipe A) for Tetelancingo;
- `pipeline_lib.amith_to_competition` (version `2026-09-30.5`) for the Amith-convention corpora.

## 2. Training recipes → `nahuatl-data/derived/<recipe_id>/`

CPU jobs, 1–2 min each. The recipe id is a hash of the recipe definition plus the mapper
version, so the same flags rebuild the same id. Each recipe's frozen `recipe.json` and `diagnostics.txt`
are in `configs/recipes/` (the `split.json` files are not included in this repository).

| Recipe | Command | Rows / hours | Used by |
|---|---|---|---|
| `recipe_3f9836a9` | `scripts/modal_run.sh src/data/prepare_data.py --extra-sources "huasteca_asr:18,openslr92_asr:40,zacatlan_asr:14,zongolica_asr:8" --azz-repeat 10 --nhw-repeat 10 --dev-all-train --max-train-seconds 60` | 57,643 / 92.6 h | 3b, 1b51, wb (CTC), KenLM text |
| `recipe_86e2fdd3` | `scripts/modal_run.sh src/data/prepare_data.py --extra-sources "huasteca_asr:18,zacatlan_asr:14" --nhw-repeat 10 --dev-all-train --max-train-seconds 60` | 25,455 / 47.8 h | 1bdc |
| `recipe_ec28a152` | `scripts/modal_run.sh src/data/prepare_data.py --extra-sources "huasteca_asr:18,openslr92_asr:120,zacatlan_asr:14,zongolica_asr:8" --azz-repeat 10 --nhw-repeat 20 --dev-all-train --max-train-seconds 60` | 116,406 / 177.9 h | 1b7c |
| `recipe_51b4b431` | `scripts/modal_run.sh src/data/prepare_data.py --extra-sources "huasteca_asr:18,openslr92_asr:40,zacatlan_asr:14,zongolica_asr:8" --azz-repeat 10 --nhw-repeat 10` | 56,514 / 87.7 h | p3a |
| `recipe_7f191fdb` | `scripts/modal_run.sh src/data/prepare_data.py --extra-sources "zacatlan_asr_mdc:14,zongolica_asr:8" --azz-repeat 10 --nhw-repeat 10` | 18,577 / 30.2 h | p3m (MDC-only) |
| `recipe_e2c1f243` | `scripts/modal_run.sh src/data/prepare_data.py --extra-sources "huasteca_asr:18,zacatlan_asr:14" --nhw-repeat 10` | 23,881 / 42.0 h | Whisper wc, w1, wb |
| `recipe_e0008b88` | `scripts/modal_run.sh src/data/prepare_data.py` (defaults: azz ×20, nhw ×42, no extra sources) | 7,917 | Whisper wlv3 |

How to read the flags:
- **`--dev-all-train`**: all 337 dev clips also go into training. It is used only for the five
  "final" CTC members (3b, 1b51, 1bdc, 1b7c, wb).
- **Held-out recipes**: these train on the 195 dev-train clips only. The fixed 142-clip dev-val
  slice (`split.json`) never enters training, so it gives an honest validation number.
- **`--azz-repeat` / `--nhw-repeat`**: oversample the dev-train clips of those varieties.
  `src/data/solve_variety_balance.py` derives the defaults (20 and 42) from the test variety mix.

Checked locally: the current code reproduces six of the seven ids exactly. `recipe_e0008b88` was
built on 2026-09-20, before three more fields joined the hashed definition (`heldout_speaker`,
the `augment_*` flags, `crossvar_max_rows`). With their default values those fields change no
row, but the same command now hashes to `recipe_718f07a3`. Use that id for wlv3 below. The
row-level equality was not re-verified.

Optional speed-up before the CTC runs (CPU, packs audio into large files):
`scripts/modal_run.sh src/train/train_omniasr_ctc.py::pack --recipe-id <id>`. Without packs
the trainer reads loose files and builds the pack on the first run.

## 3. Training the 11 members

### omniASR CTC v2 (fairseq2, `src/train/train_omniasr_ctc.py`)

Recipe for all six:
- Audited fine-tuning: input layer-norm, conv feature extractor frozen, no encoder freeze,
  length-batched steps.
- AdamW (β 0.9/0.98, no weight decay) with a tri-stage schedule: 10 % warmup from 0.01×, hold
  at the peak lr to 50 %, decay to 0.05×. bf16 autocast, seed 20260930.
- Validation every 500 steps on dev-val.
- **Checkpoint averaging**: a running average of the weights at every validation from 50 % of
  the steps onwards, saved as `avg.pt`. Every member ships `avg.pt`.

| Member | Command (`scripts/modal_run.sh --detach src/train/train_omniasr_ctc.py::main ...`) | GPU | Wall-clock |
|---|---|---|---|
| **3b** (pivot) `20260930-055940_192e4e` | `--recipe-id recipe_3f9836a9 --model-card omniASR_CTC_3B_v2 --tokenizer-name omniASR_tokenizer_written_v2 --lr 1e-5 --max-steps 5000 --max-batch-seconds 220 --grad-accum 2 --grad-checkpoint --final-mode --gpu H200 --tag F1-3b-final-alldev` | H200 | 166 min |
| **1b51** `20260930-082851_e6e748` | `--recipe-id recipe_3f9836a9 --model-card omniASR_CTC_1B_v2 --tokenizer-name omniASR_tokenizer_written_v2 --lr 2e-5 --max-steps 8000 --max-batch-seconds 220 --grad-accum 2 --grad-checkpoint --final-mode --tag F2-1b-51b4-final-alldev` | H100 | 145 min |
| **1bdc** `20260930-082847_63db81` | `--recipe-id recipe_86e2fdd3 --model-card omniASR_CTC_1B_v2 --tokenizer-name omniASR_tokenizer_written_v2 --lr 1e-5 --max-steps 5000 --max-batch-seconds 220 --grad-accum 2 --grad-checkpoint --final-mode --tag F3-1b-dc9e-final-alldev` | H100 | 92 min |
| **1b7c** `20260930-082855_c2c351` | `--recipe-id recipe_ec28a152 --model-card omniASR_CTC_1B_v2 --tokenizer-name omniASR_tokenizer_written_v2 --lr 2e-5 --max-steps 8000 --max-batch-seconds 220 --grad-accum 2 --grad-checkpoint --final-mode --tag F4-1b-7cb9-final-alldev` | H100 | 146 min |
| **p3a** `20261001-120807_af137f` | `--recipe-id recipe_51b4b431 --model-card omniASR_CTC_300M_v2 --tokenizer-name omniASR_tokenizer_written_v2 --lr 2e-5 --max-steps 4000 --grad-checkpoint --tag abl-A-all-300m-gc` | H100 | 24 min |
| **p3m** `20261001-073103_024fc7` | `--recipe-id recipe_7f191fdb --model-card omniASR_CTC_300M_v2 --tokenizer-name omniASR_tokenizer_written_v2 --lr 2e-5 --max-steps 4000 --tag abl-B-mdconly-300m` | H100 | 21 min |

The launch logs kept only a truncated copy of each command line, so the flags above are
rebuilt from the frozen configs in `configs/members/ctc_*/config.json`. Every value in those
configs comes from one of these flags or a default (for example `max_batch_seconds` 480 for the
300M runs). `--tokenizer-name` matches the frozen config; the `_v2` cards default to the same
tokenizer.

### w2v-BERT 2.0 + CTC (`src/train/train_w2vbert.py`)

| Member | Command | GPU | Wall-clock |
|---|---|---|---|
| **wb** (CTC) `20260930-180918_19135e` | `scripts/modal_run.sh --detach src/train/train_w2vbert.py --recipe-id recipe_3f9836a9 --final-mode --tag F5-w2vbert-final-alldev` (defaults: lr 5e-5, 6,000 steps, 400 s batches) | H100 | 87 min |

The model is `facebook/w2v-bert-2.0` with a CTC head and adapter. It uses its own 63-symbol
character vocabulary, `ctc_zero_infinity`, and drops rows that are CTC-infeasible. The trainer
writes the averaged model to `omniasr_runs/<run>/hf_avg/` and its labels to `labels.json`.

### Whisper LoRA voters (`src/train/train_whisper_lora.py`)

All four use LoRA on q/k/v/out_proj/fc1/fc2 with dropout 0.05, 5 % warmup and linear decay,
batch 16 and gradient checkpointing. The best checkpoint (`best/`) is chosen on dev-val
reweighted WER. All four are held-out models (no dev-val clip in training).

| Member | Command (`scripts/modal_run.sh --detach src/train/train_whisper_lora.py ...`) | GPU | Wall-clock |
|---|---|---|---|
| **wlv3** `20260920-083632_80e682` | `--recipe-id recipe_718f07a3 --model-id openai/whisper-large-v3 --epochs 3`, then resume: `--recipe-id recipe_718f07a3 --model-id openai/whisper-large-v3 --epochs 6 --resume-run <run_id>` | A100 80GB | not recorded |
| **wc** `20261001-175510_1aa717` | `--recipe-id recipe_e2c1f243 --model-id openai/whisper-large-v2 --epochs 2 --tag WC-lv2` | A100 80GB | 51 min |
| **w1** `20260930-024315_d9b2f2` | `--recipe-id recipe_e2c1f243 --model-id openai/whisper-large-v3 --epochs 2` | A100 80GB | 52 min |
| **wb** (Whisper) `20261001-175503_4d0e1c` | `--recipe-id recipe_e2c1f243 --model-id openai/whisper-large-v3 --epochs 3 --lr 3e-4 --lora-r 64 --lora-alpha 128 --mask-time-prob 0.05 --mask-feature-prob 0.02 --tag WB-lv3-r64-specaug` | A100 80GB | not recorded (3 epochs) |

Notes on the Whisper runs:
- **wlv3** was trained in two legs. The first ran 3 epochs with the flags shown; at the time the
  default recipe was `recipe_e0008b88`. It was then resumed with `--epochs 6`. The resume has to
  raise `--epochs`, because the linear schedule is already at zero after the first leg. The
  shipped `best/` was saved in the resumed leg, after 1,485 optimiser steps in total over the
  two schedules.
- **wlv3** was trained with `peft` 0.20.0; the other three Whisper members, and the pinned image,
  use 0.21.1.
- **w1** was launched with `--extra-sources "huasteca_asr:18,zacatlan_asr:14" --nhw-repeat 10`.
  Those flags resolve to the same `recipe_e2c1f243`.

## 4. Exports and packaging

```bash
# omniASR fairseq2 -> Hugging Face Wav2Vec2ForCTC fp16 (logits verified identical, max |diff| 0.0)
for run in 20260930-055940_192e4e 20260930-082851_e6e748 20260930-082847_63db81 \
           20260930-082855_c2c351 20261001-120807_af137f 20261001-073103_024fc7; do
  scripts/modal_run.sh src/train/export_hf_ctc.py --run-id $run --checkpoint avg.pt  # -> /ckpts/hf_exports/<run>@avg/
done

# Whisper: merge LoRA into the base model, convert to CTranslate2 int8_float16
for run in 20260920-083632_80e682 20261001-175510_1aa717 20260930-024315_d9b2f2 20261001-175503_4d0e1c; do
  scripts/modal_run.sh src/train/package_submission.py --run-id $run --quantization int8_float16
done                                       # -> /ckpts/runs/<run>/submission_assets/faster_whisper/
```

## 5. KenLM language models

```bash
scripts/modal_run.sh src/lm/decode_ctc_lm.py::build_lms --recipe-id recipe_3f9836a9 \
    --tag final_daily10 --extra-text openslr92_asr,zongolica_asr --daily-expr-repeat 10
```

This is a CPU job of a few minutes. It runs `lmplz -o 4 --discount_fallback --prune 0 0 1` and
writes `/ckpts/kenlm_r2/recipe_3f9836a9_final_daily10/{all,azz,nhi,nhw}_o4.arpa`.

The text comes from three sources:
- the recipe's training text, which includes all dev transcripts;
- the full OpenSLR 92 and Zongolica transcript sets;
- Daily Expressions, repeated 10 times.

The flags match the build log: `+openslr92_asr` 158,294 segments, `+zongolica_asr` 9,404,
`+daily_expr` 1,077 × 10. The sentence counts must match `configs/kenlm/lm_report.json`:

| LM | Sentences |
|---|---|
| all | 187,514 |
| azz | 157,893 |
| nhi | 11,526 |
| nhw | 9,112 |

## 6. Assembling the bundle

```bash
# 6a. the five final CTC members + the 4 LMs, laid out exactly as in the zip
scripts/modal_run.sh src/eval/eval_ensemble_real_path.py --tag final5 --no-eval \
  --members "3b=20260930-055940_192e4e@avg:0.5,1b51=20260930-082851_e6e748@avg:0.5,1bdc=20260930-082847_63db81@avg:0.7,1b7c=20260930-082855_c2c351@avg:0.5,wb=w2vbert@20260930-180918_19135e:0.3" \
  --lm-dir recipe_3f9836a9_final_daily10 --recipe-id recipe_ec28a152 --pivot 3b --combine mbr_rover
scripts/modal_run.sh src/tooling/halve_member.py --path submission_assets/final5/m_wb   # fp16 on disk

# 6b. the two held-out 300M members and the four Whisper voters (fp16 re-save + SHA-256 list)
scripts/modal_run.sh src/tooling/stage_extra.py --tag s11_extra --out tmp/s11_extra_hashes.json \
  --items "m_p3a=hf_exports/20261001-120807_af137f@avg,m_p3m=hf_exports/20261001-073103_024fc7@avg,t_wlv3=runs/20260920-083632_80e682/submission_assets/faster_whisper,t_wc=runs/20261001-175510_1aa717/submission_assets/faster_whisper,t_w1=runs/20260930-024315_d9b2f2/submission_assets/faster_whisper,t_wb=runs/20261001-175503_4d0e1c/submission_assets/faster_whisper"

# 6c. download into submission/assets/ and verify every byte (downloads CAN be silently corrupted)
modal volume get nahuatl-ckpts submission_assets/final5 tmp/final5
modal volume get nahuatl-ckpts submission_assets/s11_extra tmp/s11_extra
scripts/modal_run.sh src/tooling/hash_assets.py --tag final5 --out tmp/final5_hashes.json
#   copy tmp/final5/{m_3b,m_1b51,m_1bdc,m_1b7c,m_wb,kenlm} and tmp/s11_extra/* into submission/assets/
#   keep the committed submission/assets/ensemble.json (the exact S11 configuration)

# 6d. zip and validate (main.py at the root, every member/voter/LM named in ensemble.json present)
python src/tooling/build_zip.py --target s11_real
```

Notes on these steps:
- **6a and 6b.** During the competition these were done in stages (final5, then s10_extra, then
  s11_extra). The commands above produce the same layout in two steps.
- **6a, the exact flags.** The flags of the original `final5` call were not logged verbatim.
  The command above produces the same member directories and LM files. The committed
  `submission/assets/ensemble.json` replaces the configuration file it writes.
- **6c, if a download is corrupted.** If a hash differs, `src/tooling/block_hashes.py` +
  `src/tooling/repair_file.py` re-fetch only the damaged 4 MiB blocks.
  `src/tooling/verify_zip_hashes.py <zip> submission <hashes.json>` checks the final zip against
  the volume.

### What `ensemble.json` fixes, and where it came from

These values were chosen on the held-out dev-val slice, with paired bootstrap tests and 2-fold
CV.

| Setting | Value | Why |
|---|---|---|
| Per-member LM weight α | 0.5, 0.7 for 1bdc, 0.3 for w2v-BERT; β 0 | Per-member α sweep |
| Beam | 64 | — |
| Kept CTC output ids | 93 | Characters seen in the recipe text |
| Combiner | `mbr_rover` | Word-level ROVER around the 3B pivot, then MBR selection over [11 hypotheses + ROVER] |
| Variety routing | text-based variety ID with per-variety KenLMs, offsets azz 0 / nhi −0.3 / nhw −0.3 | Re-decode with the azz or nhi LM; nhw uses the all-variety LM |
| Long clips | split at the quietest 200 ms, 30 s windows | — |
| Whisper voters | wlv3 at position 1; wc, w1, wb appended and optional | Optional voters are skipped after 4,500 s |

### Reproducibility caveats

- **Weights.** Seeds are fixed, but GPU kernels and data loading are not bit-deterministic, so
  retrained weights will differ slightly from the released ones. The released ones are the
  reference.
- **Held-out estimate.** The held-out reweighted dev WER of the S11 configuration is 0.2952,
  measured with held-out twins of every member. The five final CTC members saw all dev clips,
  so the shipped bundle scores ~0.03 on dev, which is memorisation, not an estimate.
- **wlv3.** It was trained with an earlier revision of `train_whisper_lora.py`. That revision
  resumed the second leg from global step 990, not 1,485, a bug fixed afterwards. A retrain
  with today's code will not follow its exact mixed schedule.
