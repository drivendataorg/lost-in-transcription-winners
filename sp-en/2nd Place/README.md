# Lost in Transcription — Spanish–English, submission 3378

Victor Callejas Fuentes (`victorcf999`). Winning entry: `whisper_cn_alite_omni_v3`.
Official public WER **0.1021**, private WER **0.1016**. Lower is better.

This release documents the seven-model original entry. The organizer supplied the original model and inference files. All 41 model files have full SHA-256 fingerprints; `submission.zip` repacks those original payloads.

## Quick start (inference with the original weights)

Run in Linux/WSL2 from the extracted source folder, with `submission.zip` in its parent directory. Install Python 3.12 and `uv` first. Put the official dev download in `data/raw/enspa_dev/` as described below. This example prepares dev155 and scores it. For new audio, provide `clips/` and `test_metadata.csv`, skip dev preparation, and score only if reference transcripts exist.

```sh
bash scripts/setup_inference.sh
uv venv --python 3.12 .venv-score
uv pip sync --python .venv-score/bin/python requirements/scoring-lock.txt
.venv-infer/bin/python scripts/download_models.py --weights-archive ../submission.zip \
  --archive-sha256 7c602d0cd5b98c0b5c764852bf2c269380a9a0c1b8a63194914c9d4a5346585f
.venv-infer/bin/python scripts/prepare_dev_panel.py --data-dir data/raw/enspa_dev --out data/test
export LD_LIBRARY_PATH=$(.venv-infer/bin/python -c "import os,nvidia.cublas,nvidia.cudnn;print(':'.join(os.path.join(p.__path__[0],'lib') for p in (nvidia.cublas,nvidia.cudnn)))")
.venv-infer/bin/python scripts/run_inference.py --data-dir data/test --output submission/dev155.csv
git -c core.autocrlf=false clone https://github.com/drivendataorg/lost-in-transcription-runtime runs/official-runtime
git -C runs/official-runtime checkout --detach 3087188064b854edb72115fa8602d5b392bd7d44
.venv-score/bin/python runs/official-runtime/score.py data/test/references.csv --predicted-path submission/dev155.csv
```

Inference and packaging default to `original-3378`. The optional profile for rebuilt models is described below.

## Hardware

| Field | Specification |
|---|---|
| CPU | AMD Ryzen 9 7900X3D, 12 cores (local); original competition host CPU unavailable |
| GPU | RTX 4090 24 GB (local); A100 80 GB (competition inference) |
| Memory | 63.2 GiB local RAM; historical competition host RAM unavailable |
| OS | Ubuntu Linux under WSL2 locally; Linux competition runtime |
| Train duration | RTX 4090 measurements: Whisper large-v3 LoRA (v2b; s1 and dev10 use the same recipe) 47.9 min; turbo 29.8 min; Omni 40.0 min. The Whisper time is measured on v2b; seed/dev-repeat variants are documented below. Original Omni run: ~3.3 h on a T4. |
| Inference duration | Original competition: 592 clips in 1,712 s. Dev155: 404.3 s direct / 473.6 s container on RTX 4090 (prior validated executions; setup/extraction excluded). |

## Files and provenance

- `docs/solution-documentation.md` (the PDF is at `../reports/DrivenData-Competition-Winner-Documentation.pdf`): all 12 winner questionnaire answers, real code excerpts and figures.
- `configs/original_3378_files.json`: original 41 model, nine source and 28 outer payload hashes.
- `src/historical_inference_3378/`: exact original inference source, including historical metadata comments.
- `src/inference/`: implementation for rebuilt models, selected only with explicit `--source-profile reconstructed`. The default is `original-3378` (`src/historical_inference_3378/`).
- `assets/original-3378/bundle.zip`: original small-model/vendor bundle, including onnx-asr and its MIT notices.
- `docs/reproduction-evidence.md`: scope, metrics, discrepancies and validation limitations.

Model weights: `submission.zip` contains the original 3378 payloads, verified by full SHA-256. It is not included in this repository. These CT2 and CTC weights are sufficient for inference; training generates new adapters.

## Fresh Linux setup

Tested: Ubuntu under WSL2, Python 3.12.14, RTX 4090 24 GB; CUDA-capable NVIDIA driver, Docker with NVIDIA GPU support, `uv` 0.12.18 and `just` 1.59.0. The official run used A100 80 GB. Start these commands in a newly extracted source folder; existing environments, models and outputs are protected. Allow at least 100 GB free for environments, restored weights and a newly packaged archive; raw Miami audio requires additional space. CPU Parakeet uses 16 threads. Training and inference use separate environments.

```sh
bash scripts/setup_inference.sh
uv venv --python 3.12 .venv-score
uv pip sync --python .venv-score/bin/python requirements/scoring-lock.txt
```

Restore weights, with `submission.zip` beside this directory (change the path as necessary):

```sh
.venv-infer/bin/python scripts/download_models.py \
  --weights-archive ../submission.zip \
  --archive-sha256 7c602d0cd5b98c0b5c764852bf2c269380a9a0c1b8a63194914c9d4a5346585f
```

Restoration verifies the archive and every one of the 41 model files. Existing model outputs are protected. Parakeet downloads are fixed at revision `8f23f0c03c8761650bdb5b40aaf3e40d2c15f1ce`; Qwen is also fixed. No download is needed at inference time after restoration.

## Data preparation and training

Download the official [SP-EN dev](https://mozilladatacollective.com/datasets/cmtj5u8dn006gnz08gjnknbji) and [Bangor Miami](https://mozilladatacollective.com/datasets/cmmfulo4r018bnz07py4q9t09) archives from MDC using your own access. Authentication/terms prevent a guaranteed anonymous downloader. Extract them to:

```text
data/raw/enspa_dev/metadata.tsv
data/raw/enspa_dev/clips/
data/raw/bangor_miami/miami/chat/
data/raw/bangor_miami/miami/audios/
```

Original downloads stay unchanged. Review applicable dataset/model terms; see `docs/external_data_and_models.md`. No credentials or raw corpus are distributed.

```sh
uv venv --python 3.12 .venv-train
uv pip sync --python .venv-train/bin/python requirements/training-lock.txt
uv venv --python 3.12 .venv-convert
uv pip sync --python .venv-convert/bin/python requirements/convert-lock.txt
source .venv-train/bin/activate
bash scripts/prepare_data.sh
# Separate outputs preserve the original weights.
RUN_ROOT=runs/new-whisper MODEL_OUT=models-rebuilt/v2b bash scripts/train_whisper.sh v2b
RUN_ROOT=runs/new-whisper MODEL_OUT=models-rebuilt/s1 bash scripts/train_whisper.sh s1
RUN_ROOT=runs/new-whisper MODEL_OUT=models-rebuilt/dev10 bash scripts/train_whisper.sh dev10
RUN_ROOT=runs/new-whisper MODEL_OUT=models-rebuilt/turbo bash scripts/train_whisper.sh turbo
RUN_ROOT=runs/new-omni MODEL_OUT=models-rebuilt/omni bash scripts/train_omni.sh
```

Miami: 7,688 segments, merge gap <=1.5 s and window <=25 s, mono 16 kHz FLAC. Hold out `herring1`, `sastre3`, `zeledon9`, `herring14` (564 clips); Whisper uses 7,124 remaining segments. Omni applies separate duration/text filters: 7,098 Miami +150 dev rows, dev sampling weight 5. Whisper uses all dev with repeat 5 (dev10:10), 300 steps, batch 4 x accumulation 8, learning rate 1e-4, LoRA rank 32/alpha 16, label smoothing 0.1, prompt probability 0.5. At inference Whisper uses Spanish and no prompt. Omni uses last checkpoint at 1,600 steps, seed 42, FP16 and AdamW8bit. See `configs/` for full parameters and exact base revisions.

For an execution smoke test use `STEPS=2`, `BATCH=1 ACCUM=1 WORKERS=0` for Whisper; `MAX_BATCH_SECONDS=8 MAX_BATCH_ITEMS=1 ACCUM=1 WORKERS=0` for Omni. Choose unique run/model paths. Training can vary with hardware; use the provided weights for inference reproduction. Whisper supports strict full-state `RESUME=1`, with identical inputs/configuration and workers0; Omni resumes its last checkpoint. Do not run multiple heavy jobs on the same GPU.

## Inference on new audio, without retraining

Create `data/test/clips/` with the audio files and `data/test/test_metadata.csv` with a unique `audio_filename` column. A `submission_format.csv` with that column is also accepted. No reference transcripts are needed for prediction.

```sh
export LD_LIBRARY_PATH=$(.venv-infer/bin/python -c "import os,nvidia.cublas,nvidia.cudnn;print(':'.join(os.path.join(p.__path__[0],'lib') for p in (nvidia.cublas,nvidia.cudnn)))")
.venv-infer/bin/python scripts/run_inference.py \
  --data-dir data/test --output submission/new-audio.csv
```

The wrapper runs offline, snapshots source provenance, checks input IDs and rejects incomplete or degraded fusion. `--verify-only` verifies inputs and full hashes without GPU decoding. Do not supply a rebuilt model manifest with the original profile. The default is `original-3378`; rebuilt models require the opt-in profile described above and `--model-manifest`.

Seven members: Whisper large-v3 v2b, s1 and dev10; fine-tuned turbo; fine-tuned Omni CTC; zero-shot Parakeet ONNX and Qwen3-ASR. Equal-weight medoid-pivot ROVER combines the first three. CN fusion then uses weights 0.25/0.25/0/2/2/1.5/1 for v2b/s1/dev10/turbo/Parakeet/Qwen/Omni, temperature 1 and margin 0.3. Dev10 still affects the ROVER pivot; the pivot itself has CN weight 1. Final rules are `I`, `iprotect`, `apos`, in that order.

To reproduce dev155 from the raw official download, create a standalone view with physical audio copies and the historical evaluation quoting convention:

```sh
.venv-infer/bin/python scripts/prepare_dev_panel.py --data-dir data/raw/enspa_dev --out data/test
```

For the Miami564 selection panel after preparation, use `scripts/prepare_evaluation_panel.py --out data/evaluation/miami564` (its local audio links reference your prepared cuts). Keep the panel role and references unchanged when comparing metrics.

## Package and official offline runtime

```sh
.venv-infer/bin/python scripts/package_submission.py \
  --out submission/submission.zip --work-dir "$HOME/.cache/spen-package"
git -c core.autocrlf=false clone https://github.com/drivendataorg/lost-in-transcription-runtime runs/official-runtime
git -C runs/official-runtime checkout --detach 3087188064b854edb72115fa8602d5b392bd7d44
docker build --target runtime -t spen-official-source:3087188 runs/official-runtime/runtime
docker build -f scripts/Dockerfile.reference-runtime -t spen-reference:3087188-cudnn924 scripts
mkdir -p runs/official-runtime/submission
cp submission/submission.zip runs/official-runtime/submission/submission.zip
RUNTIME_IMAGE_REF=spen-reference:3087188-cudnn924 bash scripts/run_official_wsl.sh
```

This invokes the public runtime's `just run` with GPU access, read-only data and network disabled. The reference layer reinstalls cuDNN CUDA12 9.24.0.43 last and verifies all ten library hashes against the runtime that reproduced dev155. The historical published image was unavailable, so this route builds pinned public source; the historical image digest remains unknown. Package ZIP metadata may differ while its 28 original payloads match exactly. Existing outputs are rejected: use fresh directories or archive prior runs.

Score reference CSVs using the pinned official scorer:

```sh
.venv-score/bin/python runs/official-runtime/score.py data/test/references.csv \
  --predicted-path runs/official-runtime/submission/submission.csv
```

Dev155 original result: 353/4,994 errors, WER0.0706848218, the reference predictions and healthy full fusion. This is seen-dev diagnostic performance. It does not reproduce the private leaderboard evaluation. A new private score requires organizer reevaluation. The newly packaged clean offline-container run completed the decoder in 473.6 seconds on the RTX 4090; unpacking/startup are excluded. The clean direct WSL run took 404.3 seconds and produced the same CSV.

## Troubleshooting

- Mixed cuDNN wheel files: CUDA12 and CUDA13 cuDNN distributions share paths. `setup_inference.sh` installs the reference CUDA12 cuDNN wheel last and checks its library hashes. A plain concurrent sync can leave a mixed library payload even with correct version labels.
- Missing CUDA libraries: export the library path above; match the locked environment. The reference lock was aligned with 118 shared official-runtime packages.
- OOM or skipped members: one GPU job at a time; inspect the log and validation JSON. Full reproduction requires all seven members, zero decode errors and no ROVER fallback. A CSV alone is insufficient.
- WSL packaging allocation error: use `--work-dir` on the Linux filesystem and keep sufficient temporary space.
- Shell errors on Windows: retain LF endings (`.gitattributes`); use Linux/WSL2.
- Silent or very long clips can hallucinate or hit time guards. Historical fallback behavior is preserved; degraded results fail the local validator.
- Long concatenated reference tests: normalize each source clip before joining; unbalanced brackets otherwise affect the official normalizer.

## Integrity checks

The original-profile source/bundle failure paths can be checked without GPU or model downloads:

```sh
python -m unittest discover -s tests -v
```

The full model check is `run_inference.py --verify-only` with valid input metadata and restored weights. Aggregate evidence is in `docs/evidence/`; private transcripts and raw histories are not required.

## License

Own code: MPL-2.0 (`LICENSE`). Third-party assets retain their licenses (`NOTICE`, `docs/external_data_and_models.md`). The unchanged participant photograph is supplied for the requested announcement. The source archive excludes credentials, legal/tax documents, private histories, raw datasets and private test predictions.

To regenerate the questionnaire PDF, SVG figures and page PNGs, install `requirements/documentation-lock.txt` in a separate authoring environment and run `python scripts/render_documentation.py`. Page previews are written separately to `output/page-previews-v5/` and excluded from the delivery archives. DejaVu fonts are supplied in `assets/fonts/`, embedded in the PDF and outlined in SVG figures; syntax highlighting uses Pygments. The delivered PDF has selectable text and external hyperlinks; the PNG portrait is embedded proportionally without retouching.
