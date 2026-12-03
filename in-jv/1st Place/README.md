# Lost in Transcription — Indonesian–Javanese Track — solution of submission id-3478

- **Participant:** inyongkhafid (individual)
- **Submission:** `id-3478` ("v24-WS"). Private leaderboard WER **0.2093**, public 0.1992.
- **Submission archive:** `submission.zip` (stored by us as `submission_v2.zip`), 57,519,988,091 bytes, sha256 `c44883a97b3c3c25b277f9f4f5d8546d0a141c8da86fada2e61fd7491871ed89`.
- **Licence:** MPL-2.0 for our code. Third-party components are listed in `THIRD_PARTY_NOTICES.md`; licence texts are in `LICENSES/`.

---

## Summary

The solution is a **per-clip ensemble of six ASR members**. Their transcripts are merged with a **weighted word-level MBR + ROVER**. Every test clip is processed independently; nothing is learned from or shared across test clips.

**Members, decoding and weights**

| Member | Model (base → our training) | Hypotheses per unit | Share of the vote |
|---|---|---|---|
| Qwen3-Omni | Qwen3-Omni-30B-A3B-Instruct (thinker). LoRA (r64 on attention q/k/v/o, r8 on the MoE experts), 3 seeds averaged ("soup"), then a final stage on the development set; FP8, run in vLLM | 17 = 1 greedy + 16 sampled (T = 0.7, seed 14) | 0.35 (1 − the shares below) |
| Qwen3-ASR A | Qwen3-ASR-1.7B, full fine-tuning (2 seeds averaged) → text-only adaptation → final stage on the development set | 2 = language tag `Indonesian` and `Javanese` | together with B: 0.25 |
| Qwen3-ASR B | Qwen3-ASR-1.7B, full fine-tuning with podcast data → text-only adaptation; no development data | 2 (same tags) | (shared 0.25) |
| omniASR-LLM-7B | Meta omniASR-LLM-7B v2 in Hugging Face format; encoder LoRA (r32) + full decoder fine-tuning; no development data | 1 (language `jav_Latn`) | 0.20 |
| Whisper-2 | Whisper large-v3 + LoRA (r32), short final stage on the development set and podcasts; CTranslate2 | 1 | 0.10 |
| Whisper zero-shot | faster-whisper large-v3 (Systran), no training; language `id` with a fixed generic code-mixing prompt | 1 | 0.10 |

**Preprocessing (per clip).** Audio is decoded to 16 kHz mono. Clips longer than 28 s are cut into units of at most 28 s at low-energy points (`lib_segmen.py`); the cut depends only on that clip's own audio. Every member decodes the same units.

**Ensembling (per unit, `inference_impl.py`).** Every Omni candidate has weight 1; with 17 Omni candidates the total weight is W = 17 / (1 − 0.25 − 0.10 − 0.20 − 0.10). Each other member gets its share × W, divided equally over its candidates. Candidates are tokenised with the official scoring normaliser (`lib_teks.py`, a verbatim copy). The pivot is the MBR candidate (smallest weighted word edit distance to all others). Every pivot slot is replaced by the option with the most weight when that option has more weight than the pivot word, and an insertion is kept when its weight is ≥ 0.5. After ROVER:
- loop guard: runs of ≥ 6 identical words, or more than 4 words per second + 8, are collapsed;
- fixed normalisation: hesitation fillers (*e, em, mm, hmm*) are removed, and digits are spelled out in Indonesian.
The units of a clip are joined in order.

**How the weights were chosen.** Weights and members were chosen on the development set only, never on test data. The evaluator (`harness/`) rebuilds the package output for every development clip from the candidates of each member, exactly as `inference_impl.py` merges them, and scores it on held-out folds of the 372 development clips, grouped by conversation; the members trained on development data (Omni, Qwen3-ASR A, Whisper-2) are replaced by stage-2 models trained without the held-out conversations. A change was adopted only when it improved both folds, against a gate written before the run. The last change (WS) tested three changes together: the Qwen share 0.31 → 0.25, the new Whisper-2 member (0.10), and keeping the zero-shot Whisper (0.10). Held-out development WER 14.30 % vs 14.65 % for the previous package (−0.31 and −0.35 on the two folds).

**Synthetic data.** 13,469 synthetic utterances (61 h) of conversational Javanese, Indonesian and code-mixed speech:
- text: Gemma 4 26B-A4B (Q4_K_M GGUF, run locally with llama.cpp), prompted with a persona, a topic and two style examples from the development transcripts;
- speech: VoxCPM2 with our LoRA adapter (trained on OpenSLR 41 and *TTS Central Javanese*), voices chosen with text persona descriptions (no voice cloning), then clean / Opus codec / tempo augmentation.
The exact clips used for training are published on Mozilla Data Collective: https://mozilladatacollective.com/datasets/cmut2t2wg02binv074906cueh.

## Data

External data (the same list as our external-data disclosure form):

| # | Dataset | Used for | Licence | Where |
|---|---|---|---|---|
| 1 | OpenSLR 35, Large Javanese ASR training data set | 8,000-utterance subset: acoustic training of all trained members; full transcript file: text-only adaptation of Qwen3-ASR | CC BY-SA 4.0 | https://www.openslr.org/35/ · our unmodified copy on MDC: https://mozilladatacollective.com/datasets/cmuwuxgta009d07mfzupkk4b0 |
| 2 | OpenSLR 41, High quality TTS data for Javanese | 5,822 utterances: acoustic training, text-only adaptation; 4,000 of them trained the VoxCPM2 LoRA | CC BY-SA 4.0 | https://www.openslr.org/41/ · our unmodified copy on MDC: https://mozilladatacollective.com/datasets/cmuwux5uv009b08o5bjtelh4s |
| 3 | Synthetic Javanese–Indonesian Conversational Speech (ours) | 13,469 utterances: acoustic training | CC BY-SA 4.0 | https://mozilladatacollective.com/datasets/cmut2t2wg02binv074906cueh |
| 4 | TTS Central Javanese (R. Fithrotunnisa) | 4,519 utterances: acoustic training; 2,000 of them trained the VoxCPM2 LoRA | CC BY-SA 4.0 | https://mozilladatacollective.com/datasets/cml5bn4k900aame07u0rwidcg |
| 5 | Podcast Hari Minggoean (Indonesia) and Podcast Homostoria (Indonesia) | 10,445 utterances together; 6,199–9,486 kept after filtering, depending on the model | CC BY-SA 4.0 | https://mozilladatacollective.com/datasets/cmhlvswz200fio007c7szypw8 · https://mozilladatacollective.com/datasets/cmiepnyu1001jo207hzslvb5m |
| 6 | Common Voice Spontaneous Speech 4.0 — Javanese | 220 utterances: acoustic training, text-only adaptation | CC0-1.0 | MDC dataset `cmqi294n3004mmf07wvybp3fn` (since replaced by version 5.0: https://mozilladatacollective.com/datasets/cmu5m8duf00s2mh07yzrbn8db) |
| 7 | Common Voice Scripted Speech 26.0 — Indonesian | 4,000 utterances: acoustic training; 12,170 sentences: text-only adaptation | CC0-1.0 | MDC dataset `cmqinqwef00xonr07z4vbfovw` (since replaced by version 27.0: https://mozilladatacollective.com/datasets/cmu5wcato00cknq07yjnu14e0) |

Competition data: the Jember Javanese Spontaneous Speech Corpus (6,531 utterances, acoustic training and text-only adaptation) and the 372-clip development set (final training stage of Omni, Qwen3-ASR A and Whisper-2; evaluation of every stage; two style examples per prompt for the synthetic text). Overlap check of the synthetic texts against the development transcripts: no 8-word sequence in common.

**Training data per member** (row counts from the original run logs):

| Member | Training rows |
|---|---|
| Omni (3 seeds, identical data) | 52,025: Jember 6,531 · OpenSLR 35 8,000 · OpenSLR 41 5,822 · CV jv 220 · CV id 4,000 · podcasts 9,486 · TTS Central Javanese + synthetic batches 2 and 3 13,617 · synthetic batch 5 4,349. Final stage: development set (372). |
| Qwen3-ASR A (2 seeds) | 42,561 per epoch (the same corpora without podcasts); synthetic clips filtered by back-transcription (CER ≤ 0.35): 11,262 of 11,809 kept. Text-only adaptation, then the development set. |
| Qwen3-ASR B | 53,006 per epoch (A + podcasts); after the same filter 48,215. Text-only adaptation; no development data. |
| omniASR-LLM-7B | 45,150 clips, 94.1 h (the Omni list; TTS Central Javanese + synthetic batches 2–3 subsampled to 50 %) |
| Whisper-2 | 51,988 clips ≤ 29.9 s, 120 h (the Omni list); final stage: development set × 3 + the same number of podcast clips |
| Text-only adaptation corpus | OpenSLR 35 transcripts 185,076 · OpenSLR 41 5,822 · CV jv 221 · CV id 12,170 · Jember 6,531 |

## Setup

**Inference** uses the organisers' runtime image with nothing installed by us and no network:
- Python 3.12, torch 2.11 (CUDA 13.0), transformers 4.57.6, vLLM 0.23.0, qwen-asr 0.0.6, faster-whisper 1.2.1 / CTranslate2 4.8.2.
- `submission/` holds the exact code of the winning archive. The archive itself holds all weights under `assets/` (`weights/zip_contents.json` lists every file with its size and CRC32).
- The archive also holds one prebuilt wheel, `flash_attn-2.8.3+cu130torch2.11-cp312` (BSD-3-Clause). It is unpacked into the source folder at start-up (no pip, no network) and used after a GPU kernel test; if the test fails, the Qwen3-ASR members fall back to PyTorch SDPA attention, and the log says so.
- `omni_hf.py` is our transformers re-implementation of the omniASR LLM architecture, used to run the omniASR-LLM-7B member without fairseq2.

**Training environments.** `env/` holds the full pip freezes of the runs that recorded them (file names say which stage). Main versions:

| Component | Key packages |
|---|---|
| Omni LoRA + merge | torch 2.11.0+cu128 · transformers 5.8.1 · peft 0.21.0 · flash-attn 2.8.3 (prebuilt wheel), `experts_implementation=grouped_mm` |
| Omni FP8 | llm-compressor 0.13.0 · torch 2.13.0 · transformers 5.14.1 (CPU). Check: vLLM 0.23.0 + transformers 4.57.6 |
| Qwen3-ASR | torch 2.11.0+cu128 · transformers 4.57.6 · qwen-asr 0.0.6 |
| omniASR-LLM-7B | torch 2.11.0+cu128 · flash-attn 2.8.3; Hugging Face port from `omni_hf.py` |
| Whisper-2 | torch 2.11.0 · transformers 4.57.6 · peft 0.17.1; conversion CTranslate2 4.8.2 |
| Synthetic text | llama.cpp b10793 (official CUDA build) serving Gemma 4 26B-A4B Q4_K_M GGUF |
| Synthetic speech | VoxCPM2 (`openbmb/VoxCPM2`) + our LoRA; ffmpeg |

**Non-Python tools:** ffmpeg (audio conversion, Opus codec augmentation); llama.cpp; Docker with the NVIDIA Container Toolkit (packaging test only). See *Run training → How a job runs* for the full list of system packages.

**Repository layout:**
- `submission/` — exact code of the winning archive (byte-identical; see *Run training → Packaging* for where each file comes from);
- `training/jobs/` — the job scripts of every pipeline stage (latest versions) and their helper code (`latih/`, `kemas/`, `omni7b/`, `port_omni3b/`, …);
- `training/jobs/port_omni/` — conversion of the official omniASR-LLM-7B v2 checkpoint to Hugging Face format;
- `training/original_runs/<job>_<RUNID>/` — the exact code (`.py`, `.sh`) of every original run, copied from the per-run snapshots (data files removed);
- `training/data_prep/` — rebuilding the TTS Central Javanese list (`tts_jateng_manifest.py`, `tts_jateng_urutan.txt`, `23_konversi_tts.py`) and the packed synthetic batches (`sintetis_dari_mdc.py`) from the MDC downloads; Jember reference lists from the MDC download (`jember_ref.py`, `split_val_sesi.txt`) and clip cutting (`potong_jbr.py`), Jember spelling map (`norm_map.tsv`), TTS Central Javanese conversion (`23_konversi_tts.py`), the 4,000 Common Voice Indonesian clip ids (`cv_id_v5_ids.txt`), manifest builder (`20_manifest.py`) and text corpus builder (`21_teks_korpus.py`);
- `training/pabrik/` — synthetic data factory: prompt seeding, filters and rewriting (`teks_v1/`), batch packing (`kemas_extra.py`), personas; in `seed_prompts_run2.py` and `seed_prompts_run5.py` one example sentence taken from the development set was replaced by a placeholder, so that no development transcript is redistributed;
- `harness/` — evaluator and gate used to choose the ensemble weights, with the configuration and result of the final gate;
- `env/` — `setup_env.sh` and `tools_requirements.txt` (the toolchain, see *Run training*) and the pip freezes;
- `weights/zip_contents.json` — every file of the submitted archive with size and CRC32;
- `training/jobs/latih/tag_dev.tsv` — per-word language tags (`id`/`jv`/`both`/`unk`) of the 372 development transcripts, written by our analysis script from word frequencies in the Indonesian and Javanese training corpora; `latih/eval_dev.py` reads it if present and uses it only to report WER per language (it does not affect training). It contains the development-set transcripts (competition data), so it is not included in this repository;
- `weights/archive_sources.tsv` — the source of every file of the submitted archive (48 run outputs, 9 upstream downloads, 7 code files), matched by size and CRC32;
- `LICENSE` (MPL-2.0), `THIRD_PARTY_NOTICES.md`, `LICENSES/`.

## Hardware

All jobs ran on rented cloud machines (Verda, Finland; the VoxCPM2 LoRA on Google Cloud), one job per machine. Times are wall-clock from the launcher log, from the first start to the end marker, including environment setup, downloads and, for spot machines, restarts after evictions.

| Stage (job, run id) | Hardware | Wall time |
|---|---|---|
| Data preparation (`d1_prep 20260922T1400d1`; identical output in every run) | 16 vCPU | 0.2 h |
| Podcast preparation (`c4_podcast 20260912T1435c4`) | 8 vCPU | 0.6 h |
| Synthetic batch packing (`k2_gabung_extra 20260905T2016k2`, `20260906T2230k2`) | 16 vCPU | 0.1 h together |
| VoxCPM2 LoRA (`g1_vox_lora 20260903T0200`) | 1× NVIDIA A100 40 GB (Google Cloud `a2-highgpu-1g`, spot) | ≈ 4.5 h (span of the run log) |
| Synthetic text and speech, batch 2 (5 Sep 2026; run by hand: text with `training/pabrik/teks_v1/jalankan.sh`, speech with `training/pabrik/teks_v1/pabrik_suara_v1.py`) | 1× RTX PRO 6000 | not logged per stage |
| Synthetic text, batch 3 (`p5_teks 20260905T1153s1`, `1153s2`; `1153s0` partial) | 1× RTX PRO 6000 (96 GB) each | 3.4 h + 3.3 h |
| Synthetic speech, batch 3 (`p6_suara 20260905T1545p6a0`, `1546p6a1`) | 1× RTX PRO 6000 each | 4.4 h + 4.2 h |
| Synthetic speech, batch 5 (`p6_suara 20260906T2300s5`) | 1× RTX PRO 6000 | 5.5 h |
| Omni LoRA, seeds B / D / E (`sft_omni_tf5 20260922T1410c1`, `20260925T1910c1`, `20260925T2210c1`) | 1× H100 80 GB / 1× RTX PRO 6000 / 1× RTX PRO 6000 | 4.6 h / 6.6 h / 7.9 h |
| Omni soup (`nbest_omni_vllm 20260929T03sq`) | 1× A100 80 GB | 0.5 h |
| Omni final stage on the development set (`sft_omni_tf5 20260929T08Qs2`) | 1× RTX PRO 6000 | 1.1 h |
| Omni merge + bf16 check (`eval_omni_vllm_lora 20260929T08Qev`) | 1× RTX PRO 6000 | 0.7 h |
| Omni FP8 (`fp8_kemas 20260929T08Qfp`) + check (`eval_fp8 20260929T08Qef`) | 32 vCPU / 128 GB + 1× RTX 6000 Ada | 0.4 h + 0.3 h |
| Qwen3-ASR filter model (`t0_varian0 20260905T083859`) | 1× RTX PRO 6000 | 1.9 h |
| Qwen3-ASR A, 2 seeds (`t0_varian0 20260906T2230ub`, `20260908T0645d2`) | 1× RTX PRO 6000 / A100 80 GB | 2.8 h + 2.8 h |
| Qwen3-ASR A seed average · text-only adaptation · final stage (`s1_soup 20260908T0940sd`, `t1_teks 20260909T0910t1`, `s2_devakhir 20260909T0910s2`) | 1× A100 80 GB · 1× RTX PRO 6000 · 1× RTX PRO 6000 | 0.2 h · 0.3 h · 0.2 h |
| Qwen3-ASR B (`t0_varian0 20260912T1945t1`) · text-only adaptation (`t1_teks 20260914T0720t1`) | 1× RTX PRO 6000 / A100 80 GB · 1× RTX PRO 6000 | 6.0 h (5 starts on spot machines) · 0.2 h |
| omniASR-LLM-7B (`omni7b_jv 20260927T1312a7`) | 1× H100 80 GB | 2.7 h |
| Whisper-2 LoRA (`whisperlora_jv 20261002T00wm`) · final stage (`whisperlora_s2_jv 20261002T04s2`) | 1× A100 80 GB · 2× A100 80 GB | 1.9 h · 0.4 h |
| Packaging (`kemas_fp8 20260927T22A2kf`) | 32 vCPU / 128 GB | 0.7 h |
| Packaging + official-image tests (`k1_kemas 20260928T06A2k1r`, `20260929T11Qk1`, `20261002T08wsk5`) | 1× A100 80 GB each | 3.0 h, 3.6 h, 6.9 h |

**Inference (official runtime image, 1× A100 80 GB, run `k1_kemas 20261002T08wsk5`):** the 372-clip development set takes 1,915 s; a timing run on 2,118 clips (the size of the test set: the 372 development clips repeated) takes **6,705 s**, below the 7,200 s limit, with no member skipped. `inference_impl.py` has an internal budget of 6,450 s with a deadline per stage; if a stage would pass its deadline, the number of candidates is reduced for the remaining units and the log says so.

## Run training

All stages are shell jobs (`training/jobs/<job>.sh`). Each takes a `RUNID` and writes a `DONE`/`FAIL` marker. These are the latest versions of the scripts; some gained options for later experiments, which default to the original behaviour unless set. Byte-identical copies of the code of every original run are in `training/original_runs/<job>_<RUNID>/` (code only; the data files of the snapshots, such as manifests, are not included).

**How a job runs.** The jobs were first written for disposable cloud machines; in this release they run as a **normal user** (no root, no sudo) on your own Linux machine and change nothing outside three folders that you create:
- `LIT_ENV` — this solution's own toolchain, built once with [uv](https://docs.astral.sh/uv/) by `env/setup_env.sh`: Python 3.12.3 (uv-managed, with headers), static ffmpeg/ffprobe 6.0 (with libopus) and cmake 3.28.3, pinned with hashes in `env/tools_requirements.txt`. Nothing is installed system-wide. Every job puts it first on `PATH` and creates its Python venvs from this Python with `uv venv` (inside `LIT_DATA`); the jobs then install their pinned packages into those venvs.
- `LIT_DATA` — working folder: Python venvs, model caches, unpacked data, checkpoints and the job logs (`$LIT_DATA/logs/<job>_<RUNID>.out`). It needs a lot of free space (the jobs check for 20–170 GB before starting). Use the **same** `LIT_DATA` for all jobs: the training lists store absolute audio paths under it.
- `LIT_STORE` — local stand-in for the private bucket of the original runs. Put each input from the table below at `$LIT_STORE/<key>` (the keys are the object keys of the table; the bucket name is dropped). Every job writes its outputs and its `DONE`/`FAIL` marker there, where later stages read them.
```bash
mkdir -p ~/lit_env_in-jv ~/lit_data ~/lit_store
export LIT_ENV=~/lit_env_in-jv LIT_DATA=~/lit_data LIT_STORE=~/lit_store
bash env/setup_env.sh          # once: builds LIT_ENV with uv (about 1 GB)
# inputs, e.g. $LIT_STORE/lomba/devset.tar.gz, $LIT_STORE/lomba/v2/raw/slr41.tar, ... (table below)
RUNID=<id> [settings] bash training/jobs/<job>.sh
```
- Every job sources `training/jobs/lit_env.sh`, which checks both folders and defines `lit_s3`, a local replacement for `aws s3` (`training/jobs/lit_store.py`). The jobs name store locations as `$LIT_STORE/<key>`; an `s3://<any bucket>/<key>` argument is mapped to the same file. Settings that take an object path (`ADAPTER`, `TRAINF`, `SOUP`, `ZIP_S3`, `M0S3`, ...) take either form. `LIT_DATA` and `LIT_STORE` must be paths without spaces (the jobs use them unquoted).
- Copy the manifests of step 0 to `training/jobs/manifest/` (the jobs read them from their own folder).
- **System packages are checked, never installed:** a missing tool stops the job with a hint. Python, ffmpeg/ffprobe and cmake come from `LIT_ENV`; libsndfile comes with the `soundfile` wheel. Still needed from the operating system (Ubuntu 22.04/24.04 package names): an NVIDIA driver with CUDA for the GPU jobs (`nvcc` for the llama.cpp build in `p5_teks`), `build-essential` (gcc, g++, make), `zip`, `unzip`, `pigz`, `git`, `curl`; for some jobs also `libboost-all-dev libeigen3-dev zlib1g-dev libbz2-dev liblzma-dev` (KenLM build in `w1_w2vbert`), `python3-numpy` (`kemas_fp8` with `MODEL_B_SELISIH=1`), [uv](https://docs.astral.sh/uv/) on `PATH` (`k1_kemas`, for the official `score.py`), and for `k1_kemas` Docker with the NVIDIA Container Toolkit usable by your user. The jobs install only Python packages, into venvs under `$LIT_DATA` (pinned pip packages, prebuilt flash-attention wheels).
- Base models are downloaded from Hugging Face inside the jobs. The revisions are listed in `THIRD_PARTY_NOTICES.md` §1.
- Network: training needs network access (Hugging Face models, pip packages, GitHub for llama.cpp, KenLM, VoxCPM and the runtime repository, Docker images). Outputs, including model weights, are written to `S3/<job>/<RUNID>/` (for example `S3/fp8_kemas/<RUNID>/model_fp8/`); the final archive is written by `k1_kemas` to `S3/k1_kemas/<RUNID>/submission_v2.zip` (57.5 GB; 63.8 GB extracted).

**Inputs** (object keys as read by the jobs; each is the file `$LIT_STORE/<key>`; `S3L` = `$LIT_STORE/lomba`, `S3` = `S3L/v2`):

| Key | Content | How to obtain it |
|---|---|---|
| `lomba/devset.tar.gz` | competition development set (`indonesian_dev/metadata.tsv`, 372 clips) | the development-set download of this competition (72,772,516 bytes), saved under this name |
| `lomba/latih_paket.tar.gz`, `lomba/val_paket.tar.gz` | Jember corpus cut into utterance clips (`data/latih_klip/`, `data/val_klip/`; 6,226 + 453 clips) | Jember corpus from MDC (`cmlgm5a94008kny07nz2intus`): `python training/data_prep/jember_ref.py "<corpus>.tsv" training/data_prep/split_val_sesi.txt <dir>` (checked on 24 Oct 2026: byte-identical to our reference lists), then `training/data_prep/potong_jbr.py <mp3 dir> <dir>/latih_ref.tsv data/latih_klip` (and the same for `val`) |
| `lomba/prep_jbr/data_jawa.tar` | OpenSLR 35 audio (flac) | OpenSLR 35 (or our unmodified MDC copy) |
| `lomba/v2/raw/slr41.tar` | OpenSLR 41 audio | OpenSLR 41 (or our unmodified MDC copy) |
| `lomba/v2/raw/cv_id_26.tar.gz`, `lomba/v2/raw/cv_jv_spontan_4.tar.gz` | Common Voice Scripted 26.0 Indonesian, Spontaneous 4.0 Javanese | MDC (the releases listed in *Data*) |
| `lomba/v2/raw/cv_id_v5_ids.txt` | the 4,000 Common Voice Indonesian clips used (100,000 bytes) | `training/data_prep/cv_id_v5_ids.txt` |
| `lomba/v2/raw/tts_jateng_{train.jsonl,wav.tar}` | TTS Central Javanese, 4,519 rows (ASR and VoxCPM2 LoRA training) | MDC `cml5bn4k900aame07u0rwidcg`, see step 0 (list checked byte-identical) |
| `lomba/v2/raw/jatengsin3_{train.jsonl,wav.tar}`, `lomba/v2/raw/u0b_{train.jsonl,wav.tar}` | packed batches: TTS Central Javanese + synthetic batches 2–3; synthetic batch 5 | `training/data_prep/sintetis_dari_mdc.py` from the MDC release of the synthetic data, see step 1 (lists checked byte-identical) |
| `lomba/v2/raw/jatengsin2_{train.jsonl,wav.tar}` | TTS Central Javanese + synthetic batch 2 (6,179 rows; filter model only) | `training/data_prep/sintetis_dari_mdc.py` writes it with `jatengsin3` from the MDC release (step 1); originally packed like `jatengsin3` (`kemas_extra.py`, `k2_gabung_extra`) |
| `lomba/v2/cache/saring_<source>_<key>.jsonl` | back-transcription filter results (optional cache) | written by `t0_varian0`; if absent the job recomputes them with `CKPT_SARING` |
| `lomba/v2/raw/podcast_{train.jsonl,wav.tar}` | the two podcast datasets, cut into utterances (10,445) | output of `c4_podcast` from the MDC downloads (step 0) |
| `lomba/v2/uji_pemilih/dev_all.jsonl` | development set in training format (372 rows) | a copy of `S3/d1_prep/<RUNID>/out/dev_all.jsonl` (step 0; needed from step 2 on). The original runs took it from `S3/t0_varian0/<RUNID>/out/dev_all.jsonl`, which is the same file (`d1_prep` leaves its manifests in `$LIT_DATA/out`, which `t0_varian0` uploads) (identical, sha1 `8f7de85bb7e54475da18200c7608385cb00e7ce2`, in runs `20260906T2230ub` and `20260912T1945t1`) |
| `lomba/v2/arsip_volume/lit-v2-intiF1/fullft/omni_latih.jsonl` | the Omni training list (52,025 rows), also read by omniASR and Whisper-2 | written by `sft_omni_tf5` to `$LIT_DATA/manifest/omni_latih.jsonl`; copy it to this key after step 2 (steps 4 and 5 read it); same composition as in every Omni seed run |
| `lomba/nah/hf_omni7b/` | omniASR-LLM-7B v2 in Hugging Face format | `training/jobs/port_omni/port_omni.sh` from the official checkpoint (it reads the official fairseq2 checkpoint and tokenizer from `lomba/nah/cache/fairseq2/` (`…/omniASR-LLM-7B-v2.pt`, `…omniASR_tokenizer…`) and, `info.json` with the model configuration (required), from `lomba/nah/omni_ref/<REF_RUN>/out/` if present, otherwise the copy in `training/jobs/port_omni/ref_<REF_RUN>/`; `REF_RUN` defaults to `20260902T1330`, the run we used; the reference outputs there and in `lomba/nah/omni_ref/klip/` only feed a fidelity check, which is skipped when they are absent) |
| `lomba/nah/omni_ref/<REF_RUN>/out/` (`info.json`, `ref_omni.tsv`, `keys.txt`, `antara_*.pt`) and `lomba/nah/omni_ref/klip/` | optional: reference outputs of the official fairseq2 pipeline that `port_omni.sh` checks the port against (only `info.json` is required, and a copy is included); we used `REF_RUN=20260902T1330` (the earlier run `20260902T1313` failed and is not used) | `training/jobs/omni_ref/omni_ref.sh` (CPU, fp32) runs the official omniASR-LLM-7B v2 on 6 development clips (2 per variety, listed in `training/jobs/omni_ref/ref_klip.tsv`; put the 16 kHz clips in `lomba/nah/omni_ref/klip/`). Our `info.json` (model configuration: vocabulary size, special and language token IDs, `lang_ids`, encoder stacking), `ref_omni.tsv` (the official model's transcripts of the 6 clips) and `keys.txt` are included in `training/jobs/port_omni/ref_20260902T1330/`. The fidelity check also needs `antara_0.pt` … `antara_5.pt` (intermediate tensors, 51 MB in total, written by `omni_ref.sh`) and the 6 clips; they are not included, and without them the check is skipped. The tokenizer `omniASR_tokenizer_written_v2.model` (official omniASR asset, Apache-2.0; the same file as in the submitted archive, CRC32 `ff7f66b3`) is included in `training/jobs/port_omni/` (read by `port_omni.sh`) and `training/jobs/port_omni3b/` (read by `omni7b_jv.sh`). `omni_ref.py` is the file used by that run; `omni_ref.sh` was last saved about two hours after it, and no earlier copy was kept. The third column of `ref_klip.tsv` (the development-set transcript) is left empty here; the script does not read it. |
| `lomba/mdc_raw/podcast_minggoean/1762320200795-Hari Minggoean.tar.gz`, `lomba/mdc_raw/podcast_homostoria/1763685862325-homostoria.tar.gz` | the two podcast datasets as downloaded from MDC (read by `c4_podcast`) | MDC downloads of the podcast datasets in *Data*, saved under these names |
| `lomba/v2/<job>/<RUNID>/…` | outputs of earlier stages | written by the stages below; pass your RUNIDs through the settings in the next table |

**Launch settings of the original runs.** Settings not listed are the script defaults. Sources: our launch scripts and run journal, checked against the run logs (and, for Qwen3-ASR, the saved `training_args.bin`).

| Stage | Original RUNID | Settings |
|---|---|---|
| `d1_prep` | `20260922T1400d1` (also `20260925T1900d1`, `20260925T2200d1`, `20260927T1300d1`, `20260906T1350d1`: same output) | defaults |
| `c4_podcast` | `20260912T1435c4` | defaults |
| `g1_vox_lora` | `20260903T0200` | defaults |
| `p5_teks` | `20260905T1153s1`, `20260905T1153s2` (`…s0`: stopped early, its first-pass texts were kept) | `NSHARD=3`, `SHARD=1` / `SHARD=2` (`0`, with `RESET_A=1`) |
| `p6_suara` | `20260905T1545p6a0`, `20260905T1546p6a1` | `G1RUN=20260903T0200` (the `g1_vox_lora` RUNID; default) `KANDIDAT=raw/kandidat_run5_pilih.jsonl P5RUN=gabungan NSHARD=2 SHARD=0` / `SHARD=1`, `PERSONA_N=6` (1,200 texts × 6 personas) |
| `p6_suara` | `20260906T2300s5` | `KANDIDAT=raw/kandidat_id_v6.jsonl P5RUN=idv6 NAMA=sintetis5 PERSONA_N=4 TEMPO=1.15` (1,093 texts × 4 personas) |
| `k2_gabung_extra` | `20260905T2016k2` · `20260906T2230k2` | `NAMA=jatengsin3 TARS=raw/tts_jateng_wav.tar,raw/sintetis2_wav_arsip.tar,raw/sintetis3_s0_wav.tar,raw/sintetis3_s1_wav.tar` · `NAMA=u0b TARS=raw/sintetis5_s0_wav.tar` |
| `sft_omni_tf5` (seed B) | `20260922T1410c1` | `EXTRA=podcast__jatengsin3__u0b EPOCHS=1 LR=1e-4 BS=4 GA=4 LORA_R=64 SEED=20260913 BS_EVAL=4 LORA_EXPERTS=1` |
| `sft_omni_tf5` (seeds D, E) | `20260925T1910c1`, `20260925T2210c1` | the same with `SEED=20260926`, `SEED=20260927` |
| `nbest_omni_vllm` (soup) | `20260929T03sq` | `SOUP=<adapter_final B>__<D>__<E> BUAT_TF5=1` |
| `sft_omni_tf5` (final stage) | `20260929T08Qs2` | `TRAINF=$S3/uji_pemilih/dev_all.jsonl INIT_ADAPTER=<soup adapter of 03sq> EPOCHS=8 LR=1e-5 BS=2 GA=8 LORA_R=64 BS_EVAL=4` |
| `eval_omni_vllm_lora` | `20260929T08Qev` | `ADAPTER=<adapter_final of 08Qs2> KEEP=1 KEMAS=1 MAXSEQ=8` |
| `fp8_kemas` | `20260929T08Qfp` | `ZIP_S3=$S3/eval_omni_vllm_lora/20260929T08Qev/submission_v2.zip ZIP_SHA=<its sha256>` |
| `eval_fp8` | `20260929T08Qef` | `MODEL_S3=$S3/fp8_kemas/20260929T08Qfp/model_fp8 WER_BF16=0.0764 AMBANG=0.0798 MAXSEQ=16` (threshold = bf16 WER + 0.0034) |
| `t0_varian0` (filter model only) | `20260905T083859` | `FOLD=nodev EPOCHS=3 EXTRA=jatengsin2` (TTS Central Javanese + synthetic batch 2, 6,179 rows; 30,752 rows per epoch; seed default 20260827). Used only as `CKPT_SARING` to filter synthetic and podcast clips for Qwen3-ASR. |
| `t0_varian0` (Qwen A seeds) | `20260906T2230ub`, `20260908T0645d2` | `FOLD=nodev EPOCHS=3 EXTRA=jatengsin3__u0b SARING_SUMBER=sintetis3__sintetis5 CKPT_SARING=$S3/t0_varian0/20260905T083859/final_foldnodev BATASI_SUMBER=cv_id BATASI_IDS=raw/cv_id_v5_ids.txt`; `SEED=20260827` / `SEED=20260907` |
| `s1_soup` | `20260908T0940sd` | the two runs above, equal weights |
| `t1_teks` | `20260909T0910t1` | `FOLD=nodev M0S3=$S3/s1_soup/20260908T0940sd/final_soup T0RUNID=<any name>` (with `M0S3`, `T0RUNID` only names the local copy) |
| `s2_devakhir` | `20260909T0910s2` | `MODEL=t1_foldnodev_20260909T0910t1` (the folder `t1_teks` leaves in `$LIT_DATA/train/`; use your `t1_teks` RUNID) `TRAINF=dev_all DF=dev_all` (the development set as written by `d1_prep`); other settings default (8 epochs, lr 1e-5) |
| `t0_varian0` (Qwen B) | `20260912T1945t1` | `FOLD=nodev EPOCHS=3 EXTRA=jatengsin3__u0b__podcast SARING_SUMBER=sintetis3__sintetis5__podcast CKPT_SARING=…/20260905T083859/final_foldnodev BATASI_SUMBER=cv_id BATASI_IDS=raw/cv_id_v5_ids.txt` (seed default 20260827) |
| `t1_teks` | `20260914T0720t1` | `FOLD=nodev M0S3=$S3/t0_varian0/20260912T1945t1/final_foldnodev T0RUNID=<any name>` |
| `omni7b_jv` | `20260927T1312a7` | defaults (`PORSI=jatengsin3:0.5`) |
| `whisperlora_jv` | `20261002T00wm` | `SIMPAN=100` |
| `whisperlora_s2_jv` | `20261002T04s2` | `AD_S3=$S3/whisperlora_jv/20261002T00wm/adapter_1600` (the default; set it to your `whisperlora_jv` RUNID) |
| `kemas_fp8` | `20260927T22A2kf` | packaging, see step 7 |
| `k1_kemas` | `20260928T06A2k1r`, `20260929T11Qk1`, `20261002T08wsk5` | packaging, see step 7 |

0. **Data.**
   - Download the datasets listed in *Data* and the development set; build the Jember clip archives as in the *Inputs* table.
   - Manifests: `20_manifest.py` and `21_teks_korpus.py` read the downloads from this layout under the repository root: `devset/indonesian_dev/` (development set), `data/{latih,val}_ref.tsv` (the `jember_ref.py` output folder), `data_slr35/utt_spk_text.tsv` (+ audio), `data_slr41/{jv_id_male,jv_id_female}/line_index.tsv`, `v2/data/raw/sps-corpus-4.0-2026-06-12-jv/` (Common Voice Spontaneous 4.0 Javanese) and `v2/data/raw/cv-corpus-26.0-2026-06-12/id/` (Common Voice Scripted 26.0 Indonesian). `python training/data_prep/20_manifest.py` writes `v2/data/manifest/{jember,slr35,slr41,cv_jv,cv_id,dev}.jsonl` (OpenSLR 35: an 8,000-utterance subset with seed 20260827; Jember spelling variants mapped with `norm_map.tsv`); `21_teks_korpus.py` writes the text corpus of the text-only adaptation (`v2/data/manifest/teks_korpus.jsonl`). Copy the files of `v2/data/manifest/` into `training/jobs/manifest/`.
   - `d1_prep`: converts all audio to 16 kHz mono wav on the data disk and writes the fold manifests (52,898 rows; every run gave the same counts).
   - `c4_podcast`: cuts the two podcast datasets into utterances (10,445, 16.3 h) → `raw/podcast_{train.jsonl,wav.tar}`.
   - TTS Central Javanese: unpack the MDC download into `central_javanese_tts/` next to the scripts, with every `recordings (N).zip` extracted to `central_javanese_tts/isi/RECORDING TTS/recordings (N)/` (webm files + `mapping.tsv`); then `python training/data_prep/tts_jateng_manifest.py central_javanese_tts training/data_prep/tts_jateng_urutan.txt > central_javanese_manifest.jsonl` (the order file holds only file names; it fixes the row order, which sets the seeded language tags) and `python 23_konversi_tts.py` (webm → 16 kHz wav, 4,519 rows, language tag 50/50 `Indonesian`/none) → `tts_jateng_train.jsonl` + `wav_tts_jateng/` → `raw/tts_jateng_{train.jsonl,wav.tar}`. Checked on 24 Oct 2026 from the MDC files: manifest and `tts_jateng_train.jsonl` byte-identical to the originals (the audio paths in the list start with `$LIT_DATA/wav/`, so the list is byte-identical when `LIT_DATA=/data`; set `LIT_DATA` before running `23_konversi_tts.py` and `sintetis_dari_mdc.py`; the wav bytes depend on the ffmpeg version; durations are identical).
1. **Synthetic speech** (published on MDC; the steps below re-create it):
   - `g1_vox_lora`: VoxCPM2 LoRA on 4,000 OpenSLR 41 + 2,000 TTS Central Javanese utterances (checkpoint `step_0002000`).
   - Text: Gemma 4 26B-A4B with llama.cpp b10793. Batch 2: `training/pabrik/teks_v1/` (run 4, 277 texts). Batch 3: `p5_teks` (run 5, 3 shards) → filters and selection with `training/pabrik/teks_v1/` and `gabung_kandidat.py` → `raw/kandidat_run5_pilih.jsonl` (1,200 texts). Batch 5: Indonesian conversational texts of run 5 rewritten by `teks_v1/tulis_ulang_id_v6.py` → `raw/kandidat_id_v6.jsonl` (1,093 texts).
   - Speech: batch 2 with `teks_v1/pabrik_suara_v1.py` (277 texts × 6 personas); batches 3 and 5 with `p6_suara` (the same recipe; VoxCPM2 + LoRA, persona descriptions, clean / Opus / tempo augmentation) → `raw/sintetis{3_s0,3_s1,5_s0}_{wav.tar,manifest.jsonl}`.
   - Packing: `training/pabrik/kemas_extra.py` (training lists; language tag 50/50 with a fixed seed) and `k2_gabung_extra` (wav archives) → `raw/jatengsin3_*` (TTS Central Javanese + batches 2–3, 13,624 rows) and `raw/u0b_*` (batch 5, 4,364 rows).
   - **Rebuilding from the MDC release** (no generation needed): the MDC release holds exactly these 13,469 synthetic clips (1,660 + 7,445 + 4,364) with their transcripts and language tags. `python training/data_prep/sintetis_dari_mdc.py <extracted sintetis_jv_lit/> raw/tts_jateng_train.jsonl <out> --tar --tts-wav wav_tts_jateng/` writes `jatengsin3_{train.jsonl,wav.tar}` and `u0b_{train.jsonl,wav.tar}`, and `jatengsin2_{train.jsonl,wav.tar}` for the filter model of step 3 (TTS Central Javanese + batch 2; not compared with the original list). Checked on 24 Oct 2026: both training lists byte-identical to the originals (13,624 and 4,364 rows; again apart from the `$LIT_DATA/wav/` path prefix when `LIT_DATA` is not `/data`); the wav files of the release are the training files themselves.
2. **Qwen3-Omni** (`sft_omni_tf5` → `nbest_omni_vllm` → `sft_omni_tf5` → `eval_omni_vllm_lora` → `fp8_kemas` → `eval_fp8`):
   - LoRA r64 (α128, dropout 0) on attention q/k/v/o + LoRA r8 on the MoE expert projections (`LORA_EXPERTS=1`, peft `target_parameters`), lr 1e-4 cosine, batch 4 × 4, 1 epoch, FlashAttention-2, `grouped_mm` experts; seeds 20260913, 20260926, 20260927.
   - Soup: the three LoRA deltas are averaged exactly by concatenating the LoRA factors (`latih/82_soup_lora_cat_experts.py`; rank 192 / experts 24), with a numerical check against the averaged dense deltas.
   - Final stage: the soup adapter trained on the 372 development clips, 8 epochs, lr 1e-5, batch 2 × 8 (needs a 96 GB GPU).
   - Merge into the thinker, then FP8_DYNAMIC with llm-compressor (`lm_head`, audio tower and router gates kept in bf16; talker removed). Development WER in vLLM: FP8 0.0788 vs bf16 0.0764 (the model has seen the development set; this checks the quantisation, not accuracy).
3. **Qwen3-ASR** (`t0_varian0` → `s1_soup` → `t1_teks` → `s2_devakhir`):
   - `t0_varian0`: full fine-tuning of Qwen3-ASR-1.7B with a KL term to the frozen base (0.5 → 0), lr 2e-5 cosine (warm-up 5 %), batch 8 × 4, 3 epochs. Synthetic and podcast clips are filtered first by back-transcription with an earlier model of the same recipe (`CKPT_SARING`, CER ≤ 0.35 and the last word heard).
   - A: two seeds averaged (`s1_soup`) → `t1_teks` (text-only adaptation: text batches through the decoder with the audio encoder frozen, lr 5e-6; the input text is corrupted with the Javanese→Indonesian word map `training/jobs/latih/ind_map.json`, the default of `PETA_KORUPSI` in `latih/34_teks_denoise.py`) → `s2_devakhir` (development set, 8 epochs, lr 1e-5).
   - B: one seed with podcasts → `t1_teks`.
4. **omniASR-LLM-7B** (`port_omni` → `omni7b_jv`): put the official tokenizer `omniASR_tokenizer_written_v2.model` (from the omniASR asset download; the identical file is in the archive at `assets/model_omniasr7/`) in `training/jobs/port_omni/` and `training/jobs/port_omni3b/`; `port_omni` copies it into the converted model. official checkpoint converted to Hugging Face format (`omni_hf.py`; checked against the fairseq2 reference outputs), then encoder LoRA r32/α64 (lr 2e-4) + full decoder fine-tuning (lr 1e-5), 1 epoch (5,862 steps), language `jav_Latn`; LoRA merged.
5. **Whisper-2** (`whisperlora_jv` → `whisperlora_s2_jv`): Whisper large-v3 + LoRA r32/α64 on encoder layers 8–31 and the decoder, lr 6e-5 cosine, batch 16 × 2, 1,600 steps; final stage 30 steps, lr 3e-5, on the development set × 3 + the same number of podcast clips; merged and converted to CTranslate2 float16.
6. **Ensemble weights:** `harness/jalan_WS_eval.sh` runs the evaluator (`128_hyp_paket.py` with `97_wasit_lipat.py` and `109_per_bahasa.py`) on the per-clip candidates of every member and applies the cross-fold gate (`139_gerbang_w1.py`); the configuration is `harness/konfig/konfig_WS.json` and the result of the final gate is `harness/hasil_WS/ws.txt` (variant `pq25_wls2_zs` = the submission: 14.06 / 14.37 vs 14.37 / 14.72 on the two folds). The scripts expect our working tree (not part of this repository) at `$LIT_DATA/lomba-transkripsi` and read the candidate dumps of the member runs; they document how the weights were chosen and are not needed to reproduce the submission.
7. **Packaging** (`kemas_fp8` → `k1_kemas` × 3):
   - `kemas_fp8 20260927T22A2kf`: takes the Qwen3-ASR assets from an earlier archive of ours (`unggah_smoke/20260915T2210us`, sha256 `70674c55…`; built from the runs of step 3), adds an Omni FP8 model, the omniASR model + `omni_hf.py`, faster-whisper large-v3 (Systran) and the code.
   - The earlier archive is not published, so in this release `kemas_fp8` copies the two Qwen3-ASR models from their run outputs instead: `QWEN_S3=$LIT_STORE/lomba/v2/s2_devakhir/<RUNID>/final` (`assets/model_qwen`) and `QWEN_POD_S3=$LIT_STORE/lomba/v2/t1_teks/<RUNID>/final_foldnodev` (`assets/model_qwen_pod`), the 11 files per model listed in `weights/archive_sources.tsv` (`ZIP_LAMA_S3`/`ZIP_LAMA_SHA` are no longer used). No packaging step needs an archive from outside this pipeline: each `k1_kemas` run below starts from the zip written by the step before it (`ZIP_S3`). To build the final archive directly, run `kemas_fp8` with the final Omni FP8 model (`MODEL_FP8_S3=$LIT_STORE/lomba/v2/fp8_kemas/<RUNID>/model_fp8`), the omniASR model (`OMNIASR_S3`, `omni7b_jv` output `hf_omni7b_jv`) and `WHISPER=1`, then one `k1_kemas` with `ZIP_S3=<that zip>`, `MAINPY=main_kolam3w2_pq25.py`, `TAMBAH_URL=<the flash_attn-2.8.3+cu130torch2.11 wheel of mjun0812/flash-attention-prebuild-wheels v0.9.4>` and `TAMBAH_DIR_S3=assets/model_whisper2=$LIT_STORE/lomba/v2/whisperlora_s2_jv/<RUNID>/ct2_t2full` (the `GANTI_MODEL_S3` step is then not needed). This shortened sequence has not been run.
   - `k1_kemas 20260928T06A2k1r`: replaces the inference code and adds the flash-attention wheel; full test in the official image.
   - `k1_kemas 20260929T11Qk1`: replaces the Omni model by the soup FP8 model of step 2 (`GANTI_MODEL_S3`).
   - `k1_kemas 20261002T08wsk5`: replaces `inference_impl.py` (`kemas/main_kolam3w2_pq25.py`), adds `assets/model_whisper2` (step 5); smoke test, development set and the 2,118-clip timing run in the official image; sha256 computed before the tests (`c44883a9…`).
   - Where each file of `submission/` comes from: `main.py` = `kemas/main_bisu.py` (keeps the platform log short), `inference_impl.py` = `kemas/main_kolam3w2_pq25.py`, `lib_segmen.py`, `lib_teks.py` (official scoring normaliser), `lib_selisih.py` (`kemas/`), `omni_hf.py` (`port_omni3b/`). All are byte-identical to the files in `training/original_runs/k1_kemas_20261002T08wsk5/` and `…/kemas_fp8_20260927T22A2kf/`.
   - All 64 files of the archive were checked on 24 Oct 2026 (CRC32 from the archive's central directory): 48 model files equal the outputs of the runs above (Omni FP8 `08Qfp`, Qwen A `0910s2`, Qwen B `0720t1`, omniASR `1312a7`, Whisper-2 `04s2`), the omniASR tokenizer equals the file of the port, the zero-shot Whisper files and the flash-attention wheel equal their upstream downloads, and the 7 code files equal `submission/`.

**Weights:** the exact submitted archive (57,519,988,091 bytes, sha256 `c44883a97b3c3c25b277f9f4f5d8546d0a141c8da86fada2e61fd7491871ed89`), with all weights. It is not included in this repository. To get the weights, retrain the models with the steps in "Run training". `weights/zip_contents.json` lists every file of the archive with its size and CRC32.

## Run inference

**Requirements.** Linux x86-64; 1× NVIDIA GPU with 80 GB (the platform used 1× A100 80 GB); NVIDIA driver with CUDA 13 and the NVIDIA Container Toolkit; Docker; about 250 GB of free disk (in our re-run the disk use peaked at about 160 GB: image and container layer 104 GB, archive 54 GB). No network is needed while it runs.

**Re-run on a fresh machine.** We ran the steps below exactly as written on a fresh NVIDIA A100 80 GB machine on 24 Oct 2026: the image pull took 949 s; downloading the archive with the link and `aria2c` (16 connections) plus the sha256 check took 252 s; the 372 development clips took 1,916 s and gave development-set WER 0.1068 (0.1072 in our packaging test before submission; some members were fine-tuned on the development set, so this checks reproducibility, not accuracy on unseen data; vLLM output depends slightly on the GPU and batch order). Renamed 44.1 kHz stereo WAV copies of two development clips and an 87-second recording made from four clips were also transcribed (3 rows for 3 files; the two copies gave nearly the same transcripts as the original clips).

**Steps** (from a fresh machine):
```bash
# 1. official runtime image (GPU)
git clone https://github.com/drivendataorg/lost-in-transcription-runtime
cd lost-in-transcription-runtime
git checkout 3087188064          # latest commit as of October 2026 (the runtime itself last changed in a3540ce, 9 Sep 2026)
IMG=lostintranscriptionprodacr.azurecr.io/lost-in-transcription-competition:gpu-latest
docker pull $IMG                 # = tag gpu-a3540ce7e72f0c65ef8dfbbe84003f82caa80395
#    If the registry is no longer available: docker build runtime/ --platform=linux/amd64 --target runtime --tag $IMG
#    (our packaging tests used this build of the same runtime files)

# 2. the exact submitted archive: code + all weights (not included in this repository; see "Weights")
mkdir -p submission
cp /path/to/submission.zip submission/submission.zip
sha256sum submission/submission.zip   # c44883a97b3c3c25b277f9f4f5d8546d0a141c8da86fada2e61fd7491871ed89
chmod 777 submission             # the container runs as user runtimeuser (uid 1000) and writes submission.csv and log.txt into this folder

# 3. audio to transcribe
mkdir -p data/data/clips
cp /path/to/audio/* data/data/clips/
(echo audio_filename; ls data/data/clips) > data/data/test_metadata.csv

# 4. run (GPU)
docker run --rm --gpus all --shm-size=8g --network none \
  --mount type=bind,source="$PWD/data/data",target=/code_execution/data,readonly \
  --mount type=bind,source="$PWD/submission",target=/code_execution/submission \
  $IMG
```
- **Do not use `just pull` / `just run`** from the runtime repository: `just run` starts the container **without `--gpus`**, and both use the tag `:latest`, which the registry does not have.
- The container unzips `submission/submission.zip` into `/code_execution/src` and runs `python src/main.py`.
- **Output:** `submission/submission.csv` with the columns `audio_filename,transcript`, one row per input file, in input order; the platform log is `submission/log.txt`.
- **Interim files** (inside the container, removed with it): 16 kHz wav copies of the input (`src/wav16/`) and the candidates of each stage (`src/tahap_*.json`), about 2 GB for a test-size input.

**New data** (any clip, in or out of the test set): put the audio files in `data/data/clips/` (any format and length that `librosa` reads; converted to 16 kHz mono internally) and list them in `data/data/test_metadata.csv` (column `audio_filename`). No retraining, no manual input and no network are needed; every clip is processed independently. For inputs much larger than the test set, raise the internal budget with `-e LIT_BUDGET=<seconds>` (default 6,450); otherwise candidates are reduced for the units that would pass a stage deadline (the output stays complete; the log says so).

**Start-up and order of stages:** the flash-attention wheel is unpacked and tested; audio is converted and cut into units; then Omni (greedy + 16 samples, vLLM), Qwen3-ASR (2 models × 2 language tags), omniASR-7B, Whisper zero-shot and Whisper-2 run one after another, each in its own subprocess with a deadline; MBR + ROVER runs at the end on CPU.

**Pitfalls we hit:**
1. Platform log limit: `main.py` is a thin wrapper that keeps the log short and calls `inference_impl.py`.
2. vLLM and transformers in one process re-initialised CUDA in forked workers; every member therefore runs in its own subprocess.
3. Archive size: we kept the archive below 62 GB, the largest size we had seen the platform accept.
4. Omni repetition loops: handled by the loop guard.

