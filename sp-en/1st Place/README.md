# Lost in Transcription — Spanish–English Track — solution of submission id-3329 (#1 on the final private leaderboard)

- **Participant:** inyongkhafid (individual)
- **Winning submission:** `id-3329` ("v15"). Private leaderboard WER **0.0996** (#1). Public 0.0994.
- **Submission archive:** `submission.zip`, 56,467,769,401 bytes, sha256 `fb40c7c43bb65b36cd53eea427a85c358bb9541dfe21fe297fd5f3b528654439`.
- **Licence:** MPL-2.0 for our code. Third-party components are listed in `THIRD_PARTY_NOTICES.md`.

---

## Summary

The solution is a **per-clip ensemble of six ASR model families**, merged with a **family-weighted word-level ROVER**. Each family brings different errors, and the weighted vote is where most of the gain came from. Every test clip is processed independently; nothing is learned from or shared across test samples.

**Families, decoding and weights**

| Family | Model (base → our training) | Hypotheses per clip | ROVER weight |
|---|---|---|---|
| Qwen3-ASR | Qwen3-ASR-1.7B, full SFT: r2 (Bangor Miami) → r3 (+ 15–40 s windows) → r3ft (+ competition dev set) | 17 = r3ft greedy + r3ft beam-8 n-best (8) + r3 beam-8 n-best on ≤ 12 s segments (8) | 0.45 |
| Whisper | Whisper large-v3, LoRA fine-tuned (Bangor + DS-3), CTranslate2 fp16 | 2 = language `es` + language auto-detect | 0.22 |
| VibeVoice-ASR | 9B, zero-shot, with a fixed generic code-switching context sentence | 1 | 0.08 |
| Qwen3-Omni | Qwen3-Omni-30B-A3B, LoRA fine-tuned (Bangor + DS-3), FP8, run in vLLM | 1, plus tempo-perturbed copies (0.95×, 1.05×) for clips ≤ 60 s | 0.25 |
| Parakeet-TDT | parakeet-tdt-0.6b-v3, fine-tuned (Bangor + DS-3), no-NeMo runtime | 1 (clips ≤ 60 s only) | 0.12; other families × 0.88 |
| Cohere Transcribe | 2B encoder–decoder, full fine-tuning (Bangor + DS-3), run in vLLM | 1 | 0.06; other families × 0.94 |

**Preprocessing (per clip).** Audio is decoded to 16 kHz mono. Each family uses its own unit policy:
- Qwen r3ft decodes the whole clip. Clips longer than 60 s are cut into ≤ 12 s pieces.
- Qwen r3 beams decode ≤ 12 s segments.
- Whisper and VibeVoice decode the whole clip.
- Omni uses ≤ 28 s units for clips longer than 60 s.
- Parakeet and Cohere decode the whole clip. Clips longer than 30 s are cut into ≤ 28 s chunks.
All cuts are made at low-energy points and depend only on that clip's own audio.

**Ensembling.** Candidates first go through three cleaning steps:
- loop collapse: runs of ≥ 6 identical consecutive words are reduced to one;
- duration guard: candidates with more than max(12, 4 × duration-in-seconds) words are dropped, which catches hallucinated beams;
- spelling post-processing (`pasca`): a fixed table of informal-spelling normalisations such as *gonna → going to*.
They are then aligned and voted word by word with family weights. Each family's weight is shared among its members, and an insertion threshold of 0.5 applies. An MBR consensus pick is computed as a safety fallback.

**How weights were chosen.** Weights were chosen on a clean, speaker-disjoint evaluator, never on test data:
- the competition dev set is split into two speaker folds, and r3ft is retrained without the speakers of the evaluated fold;
- long-audio arms concatenate the audio of 4, 8 or 18 dev clips of the same speaker (≈ 1, ≈ 2 and ≈ 4 minutes) and decode them exactly as the package does.

Each addition was pre-registered with a gate before the run. For the last addition (Cohere) the gate was:
- dev Δ ≤ −0.08;
- both folds < 0;
- CI95 upper < +0.05;
- every long arm ≤ +0.02.

Cohere did **not** pass it: dev −0.04, 4-clip arm −0.10, 18-clip arm +0.06. It was adopted on weight of evidence:
- its weight (0.06) was selected cross-fold from {0.06, 0.10, 0.14};
- a second, independently trained Cohere variant showed the same direction;
- it had the best projected leaderboard score.

On the private leaderboard v15 scored 0.0996 and v13 0.1007; v14t (v15 without Cohere) was not submitted, so this difference also includes the Omni tempo TTA of v14t.

**Synthetic data (DS-3).** 2,233 synthetic code-switched utterances. The training copy (9.98 h) was built in four steps:
- text from gpt-oss-20b;
- speech from Qwen3-TTS, with voices designed from text descriptions;
- kNN-VC voice conversion toward 37 adult Bangor Miami speakers;
- voice-note degradation (timing, echo, noise, codec).
DS-3 was used to train the Whisper, Parakeet, Omni and Cohere members. It is on Mozilla Data Collective: https://mozilladatacollective.com/datasets/cmw3utp0g005b06modoh1r9cp (re-published under this link on 6 Nov 2026 at MDC's request with a revised description; same audio and transcripts; `training/jobs/vc_es/ds3_dari_mdc.py` was re-checked on this release on 14 Nov 2026: 2,233 clips, 62 personas). At MDC's review request (October 2026), the published version contains the synthetic speech **before** the voice-conversion step (5.78 h, the same 2,233 utterances, file names and transcripts). The training copy is rebuilt from it with the steps in *Run training → 1*. The exact training copy is kept privately and can be provided to the organisers for verification.

## Setup

**Inference.** Uses the organisers' runtime image with nothing installed by us and no network:
- Python 3.12, torch 2.11 (CUDA 13.0), transformers 4.57.6, vLLM 0.23.0, qwen-asr 0.0.6, faster-whisper 1.2.1 / CTranslate2 4.8.2. Every package version is pinned in `runtime/pyproject.toml` and `runtime/uv.lock` of the runtime repository (commit `3087188064`).
- `submission/` holds the exact code of the winning zip. The zip itself holds all weights under `assets/`.
- Large bf16 weights are stored losslessly compressed (`pak16.py`). The r3ft weights are stored as a 16-bit delta to r3 (`selisih16.py`). Both are restored at start-up and checked against sha256.

**Training environments** (`env/` holds the full pip freezes of the runs that recorded them; for the other runs no full pip freeze was recorded, and their key packages are listed here and pinned in the job scripts):

| Component | Key packages |
|---|---|
| Qwen r2 / r3 / r3ft | torch 2.11.0+cu128 · transformers 4.57.6 · flash-attn 2.8.3 (prebuilt wheel) · qwen-asr 0.0.6 |
| Whisper-FT | torch 2.11.0+cu128 · transformers 4.57.6 · peft 0.17.1 · accelerate 1.15.0. Conversion: ctranslate2 4.8.2 (faster-whisper 1.2.1) |
| Parakeet-FT | torch 2.7.1+cu128 · nemo-toolkit 2.4.0 · lightning 2.4.0 |
| Omni LoRA + merge | torch 2.11.0+cu128 · transformers 5.8.1 · peft 0.21.0 · flash-attn 2.8.3 (`experts_implementation=grouped_mm`) |
| Omni FP8 | llm-compressor 0.13.0 · torch 2.13.0 · transformers 5.14.1. Validation: vLLM 0.23.0 + transformers 4.57.6 |
| Cohere-FT | torch 2.11.0+cu128 · transformers 5.8.1 (native Cohere ASR). Conversion and validation: transformers 4.57.6 + vLLM 0.23.0 |
| DS-3 text | llama.cpp (pinned tag b10793, CUDA build) serving `gpt-oss-20b` MXFP4 GGUF |
| DS-3 speech | qwen-tts (Qwen3-TTS-12Hz-1.7B VoiceDesign + Base) · kNN-VC via torch.hub (torch/torchaudio 2.8) · ffmpeg |

**Non-Python tools:** ffmpeg (audio conversion and codec chain); llama.cpp (built from source).

**Repository layout:**
- `submission/` — exact code of the winning `submission.zip` (byte-identical, sha256-checked);
- `training/jobs/<job>/` — one directory per pipeline stage (14 stages); `training/jobs/lit_env.sh` and `lit_store.py` — shared setup and the local stand-in for the bucket (see *Run training*);
- `training/data_prep/` — `parse_cha.py` (Bangor utterance table) and `bangun_sft_es.py` (dev set in training format);
- `training/original_runs/<job>_<RUNID>/` — the exact code (`.py`, `.sh`) of every original training and packaging run, copied from the per-run snapshots (data files removed);
- `training/qwen_r2/` — SFT recipe of the Qwen3-ASR r2 base model (`miami_sft_r2.sh`; `miami_sft.sh` is the earlier r1 variant);
- `harness/` — evaluators used to choose the ensemble weights;
- `env/` — pip freezes;
- `weights/MANIFEST_v15.json` — file list, sizes, CRC32 and sha256 of the submitted weights;
- `LICENSE` (MPL-2.0), `THIRD_PARTY_NOTICES.md`, `LICENSES/`.

## Hardware

| Stage (run id) | Hardware | Wall time (incl. setup and downloads) |
|---|---|---|
| Qwen r2 SFT (7 Aug 2026, before the track opened) | 1× NVIDIA A100 40 GB (Google Cloud `a2-highgpu-1g`, spot VM), per the project's launch script and notes | Exact time not logged. r1 results were committed at 15:25 WIB and r2 results at 18:35 WIB, so both r2 attempts (the first stopped at step 600 by a full disk) and validation inference fit within ≈ 3.2 h. 3 epochs = 3,198 optimizer steps (`trainer_state.json`). |
| Qwen r3 (`r3_es 20260922T1510r3b`) | 1× NVIDIA RTX PRO 6000 (96 GB) | ~0.6 h |
| Qwen r3ft (`r3ft_es 20260922T1545rf`) | 1× RTX PRO 6000 | ~0.25 h |
| DS-3 text (`teksg_es 20260924T0330p2`) | 1× RTX PRO 6000 | ~2.8 h |
| DS-3 TTS + QC (`synaudio_es 20260924T0515a2`) | 1× RTX PRO 6000 | ~2.0 h |
| DS-3 voice conversion + QC (`vc_es 20260924T0845vc`) | 1× RTX PRO 6000 | ~0.3 h |
| DS-3 difficulty (`kesulitan_es 20260924T0915k4`) | 1× RTX PRO 6000 | ~0.6 h |
| DS-3 child-voice filter (`saring_es 20260924T1130sr`) | 16 vCPU | ~0.15 h |
| Omni LoRA (`omni_es 20260924T1215a3`) | 1× RTX PRO 6000 | ~1.4 h |
| Omni merge + FP8 + check (`omnipak_es 20260924T1545pk`) | 2× RTX PRO 6000 | ~0.4 h |
| Whisper-FT (`whisperft_es 20260927T0230wr`) | 1× RTX PRO 6000 | ~1.1 h |
| Parakeet-FT + export (`parakeetft_es 20260928T1046pk`, `…1140ek`) | 1× RTX PRO 6000 | ~0.4 h + 0.2 h |
| Cohere-FT (`cohereft_es 20261001T1705cf`) + conversion (`cohrt_es 20261001T1735rt`) | 1× NVIDIA A100 80 GB | ~0.8 h + 0.15 h |
| Packaging + official-image test (`kemas_es 20261001T2035k15`) | 1× RTX PRO 6000 | test: smoke 247 s, full 1,242 s on 155 dev clips |

**Total training of the v15 chain ≈ 11.4 GPU-hours.** This is wall-clock time from the launcher logs, including environment setup. It excludes the August r2 SFT (≤ ≈ 3.2 h on one A100 40 GB; see the table).

**Inference on the organisers' machine (1× A100 80 GB):** unzip 5.6 min plus `main.py` 90.3 min for the 592 test clips, inside the 120-minute limit. `main.py` has an internal time planner: if a lane would exceed the budget, it skips the lowest-priority lane.

## Run training

All stages are shell jobs (`training/jobs/<job>/<job>.sh`). Each takes a `RUNID` and writes a `DONE`/`FAIL` marker. These are the latest versions of the scripts: after the original runs, several of them gained options for later experiments, which default to the original behaviour in the cases we checked (the exception, `UMUR_MIN` of `vc_es`, is explained in step 1). Byte-identical copies of the code of every original run are in `training/original_runs/<job>_<RUNID>/` (code only; the data files of the snapshots, such as `ujaran.tsv` and dev-set manifests, are not included).

**How a job runs.** The original runs used disposable cloud GPU VMs. In this release the jobs run as a normal user on your own Linux machine (Ubuntu 22.04/24.04, NVIDIA driver and CUDA), need no root, and change nothing outside three folders that you create:
- `LIT_ENV`: this solution's own toolchain, built once with [uv](https://docs.astral.sh/uv/) by `env/setup_env.sh`: Python 3.12.3 (uv-managed, with headers), static ffmpeg/ffprobe 6.0 and cmake 3.28.3, all pinned with hashes in `env/tools_requirements.txt`. It replaces the `apt-get` installs of the original runs, so nothing is installed system-wide and other projects on the machine are not affected. Every job puts it first on `PATH` and creates its Python venvs from this Python with `uv venv` (inside `LIT_DATA`); the job scripts then install their pinned packages into those venvs. The package versions of the original runs are recorded in `env/*_venv_*.txt`.
- `LIT_DATA`: working folder (venvs, model caches, unpacked data, checkpoints, logs). It needs a lot of space (the Omni stages need several hundred GB). Use a path without spaces.
- `LIT_STORE`: local stand-in for the bucket of the original runs. Each input in the table below goes to `$LIT_STORE/<key>` (for example `$LIT_STORE/lomba/es/enspa_dev.tar.gz`). Each job writes its outputs and `DONE`/`FAIL` markers there too, under the keys that later stages read. Use a path without spaces.

```bash
mkdir -p ~/lit_env_sp-en ~/lit_data ~/lit_store
export LIT_ENV=~/lit_env_sp-en LIT_DATA=~/lit_data LIT_STORE=~/lit_store
bash env/setup_env.sh                            # once: builds LIT_ENV with uv (about 1 GB)
cp ujaran.tsv training/jobs/<job>/              # step 0
RUNID=<id> [settings] bash training/jobs/<job>/<job>.sh 2>&1 | tee -a "$LIT_DATA/logs/<job>_<id>.out"
```

- Every job sources `training/jobs/lit_env.sh`, which checks both folders and defines `lit_s3`, a drop-in for `aws s3` on the local folder `$LIT_STORE` (`training/jobs/lit_store.py`; it also accepts `s3://<bucket>/<key>` and maps it to `$LIT_STORE/<key>`). No cloud storage or AWS CLI is used.
- **Requirements.** Python, ffmpeg/ffprobe and cmake come from `LIT_ENV` (above); `libsndfile` comes with the `soundfile` wheel. What remains is the operating-system base, which uv cannot provide and which a standard Ubuntu 22.04/24.04 GPU server image already has: an NVIDIA driver and the CUDA toolkit with `nvcc` (`teksg_es` builds llama.cpp), `gcc`/`g++`/`make`, `git`, `curl`, `tar`, `unzip`, `script` (util-linux), [`uv`](https://docs.astral.sh/uv/), and for `kemas_es` only, Docker Engine with the NVIDIA Container Toolkit, usable without sudo. The jobs **check** these and stop with a hint if one is missing; they never install anything system-wide. Python packages are installed by the jobs into venvs under `$LIT_DATA` (pinned versions).
- The script output goes to the terminal; the original launcher saved it as the job log, which the command above reproduces. Jobs resume from what is already in `$LIT_DATA` when rerun with the same `RUNID`, and skip a stage whose `DONE` marker is already in `$LIT_STORE`.
- Several stages that share intermediate results (for example `kesulitan_es` and `omnipak_es`, see the table of launch settings) expect them in the same `$LIT_DATA`. When disk space is short, `omni_es` and `omnipak_es` delete re-creatable intermediates of other runs in `$LIT_DATA` (merged Omni models, unpacked synthetic audio whose tar is in `$LIT_STORE`), as the original runs did on their volume.
- Base models are downloaded from Hugging Face inside the jobs. The revisions we used are listed in `THIRD_PARTY_NOTICES.md` §1 and §4.

**Inputs** (keys as read by the jobs, each stored as `$LIT_STORE/<key>`; in the scripts `S3L` = `$LIT_STORE/lomba` and `S3` = `$LIT_STORE/lomba/es`):

| Key | Content | How to obtain it |
|---|---|---|
| `lomba/miami/miami.tar.gz` | Bangor Miami corpus: `miami/{audios,chat,word_level_tsvs,metadata}/`, `miami/Miami_doc.pdf` | MDC dataset `cmmfulo4r018bnz07py4q9t09` (file `bangor-miami-spanish-english-corpus-36d9f971.tar.gz`, 1.12 GB), saved under this name. Our copy: 1,199,355,238 bytes, sha256 `b2d3a0e4b6eadd9347bf79c97bdcca19fdb13e69c5a390009e849330545278a1`. |
| `lomba/es/enspa_dev.tar.gz` | competition dev set (`enspa_dev/metadata.tsv`, `enspa_dev/clips/*.mp3`, 155 clips) | the dev-set download of this competition (17,031,752 bytes), saved under this name. `kemas_es` (packaging test only) also reads the dev labels as `training/jobs/kemas_es/ground_truth_dev.csv` (the competition's dev ground-truth CSV, copied there like `ujaran.tsv`). |
| `lomba/es/sft_es.tar` | dev set in training format | `python training/data_prep/bangun_sft_es.py <extracted enspa_dev/> <dir>` then `tar cf sft_es.tar -C <dir> sft_es`. Checked against our archived copy: 155/155 wav files byte-identical; manifests identical except 25 `duration` values that differ by ≤ 0.01 s, which the trainer reads only as `int(duration)` (identical for all 155). `r3ft_es` and `whisperft_es` check the sha256 of the original archive; for a rebuilt tar, set `SFT_SHA=<its sha256>` after checking the 155 files. |
| `lomba/juara_miami_r2/checkpoint-3198/` | Qwen3-ASR r2 | output of step 2 (r2 SFT); `miami_sft_r2.sh` stores its checkpoint under this key. |
| `lomba/es/v2/<job>/<RUNID>/…` and `lomba/es/synaudio_siap_<RUNID>.tar` | outputs of earlier stages | written by the stages below; pass your RUNIDs through the settings in the next table |
| `lomba/es/devpanjang.tar`, `lomba/es/kontigu.tar` | long-audio evaluation sets of `r3_es` | evaluation only (no model depends on them). Not part of the release inputs; when they are absent, `r3_es` skips those two arms. |
| `lomba/es/runtime/lit_runtime_repo.tgz` | snapshot of the official runtime repository (packaging test only) | `git clone https://github.com/drivendataorg/lost-in-transcription-runtime` (commit `3087188064` or later), packed as `rtrepo/` |

**Launch settings of the original runs.** Settings not listed are the script defaults. Sources: the `BOOT` line of each run log, and our run journal. Where a default is an original RUNID (`R3_RUN`, `BASE_B2`, `SYN_RUNS`, `PASANGAN`), set it to the RUNID of your own run of that stage.

`whisperft_es`, `parakeetft_es` and `cohereft_es` also decode three long-audio evaluation arms (k4/k8/k18) built from manifests of a `panjang8_es` job that is not in this release. When those manifests are not in `$LIT_STORE` (`lomba/es/v2/panjang8_es/<RUNID>/out/manifest.jsonl`), the jobs skip the arms; training, the dev-set decode and the export are unchanged. The optional experiment modes `TAHAP2_B2`, `POTONG_WH`, `POTONG_RT` and `RT_POTONG` still need them.

| Stage | Original RUNID | Settings |
|---|---|---|
| `r3_es` | `20260922T1510r3b` | defaults (init = r2 `checkpoint-3198`; see `AWAL_B2` in the Inputs table) |
| `r3ft_es` | `20260922T1545rf` | defaults (`BASE_B2` = r3 output `…/r3_es/<RUNID>/r3_final`) |
| `teksg_es` | `20260924T0330p2` | `N_CONVO=360 NP=16 PROMPT_VERSI=2`, `MODELS='gptoss20\|ggml-org/gpt-oss-20b-GGUF\|gpt-oss-20b-MXFP4.gguf'` (gpt-oss-20b only) |
| `synaudio_es` | `20260924T0515a2` | `TEKS_S3=$S3/teks_syn_gptoss20_v2_<teksg RUNID>.jsonl`, `PROMPTS_S3=` the `prompts.jsonl` written by that teksg run; `R3_RUN=<r3_es RUNID>` (QC model; default = the original run) |
| `vc_es` | `20260924T0845vc` | `SUMBER=<synaudio RUNID> TOPK=4 UMUR_MIN=0`; `R3_RUN=<r3_es RUNID>` (default = the original run) |
| `kesulitan_es` | `20260924T0915k4` | `SUMBER=<vc RUNID> GRID_NAMA=v2`. The calibration chose level g1 (DONE marker: `K=g1`); `K_TETAP=g1` skips the calibration. Runs on the `$LIT_DATA` of an earlier Omni run, which must already hold `$LIT_DATA/venv_vllm`, `$LIT_DATA/devwav/` (155 dev wavs) and the Omni FP8 model `$LIT_DATA/omni_fp8_20260923T1658oB` (= `omni_es 20260923T1658oB`, same settings as `1215a3` without `SYN_TAR`, i.e. Bangor windows only, packed by `omnipak_es 20260923T1955pk`). That model only decodes the produced audio to report its WER; with `K_TETAP=g1` the audio does not depend on it, and the job skips that report when the model is absent (`venv_vllm` and `devwav/` are still needed). |
| `saring_es` | `20260924T1130sr` | none (default source/target pairs `PASANGAN`: `0915k4 → 1130sb` is DS-3). For your runs: `PASANGAN="<kesulitan RUNID>:<output RUNID>"` |
| `omni_es` | `20260924T1215a3` | `SYN_TAR=$S3/synaudio_siap_<saring output, ours 20260924T1130sb>.tar LORA_EXPERTS=1 LORA_DROPOUT=0` |
| `omnipak_es` | `20260924T1545pk` | `AD_RUN=<omni_es RUNID>`. Runs on the `$LIT_DATA` of that `omni_es` run (base model, adapter and venvs). |
| `whisperft_es` | `20260927T0230wr` | defaults (`SYN_RUNS` default = `20260924T1130sb`) |
| `parakeetft_es` | `20260928T1046pk`, then `20260928T1140ek` | defaults (`SYN_RUNS` default = `20260924T1130sb`, one RUNID); the second run adds `EKSPOR=500` (export of the no-NeMo runtime) |
| `cohereft_es` | `20261001T1705cf` | defaults (`SYN_RUNS` default = `20260924T1130sb`) |
| `cohrt_es` | `20261001T1735rt` | `CF=<cohereft RUNID> CEK=600` |
| `kemas_es` | `20261001T2035k15` | packaging, see step 8 |

0. **Data.**
   - Bangor Miami corpus: BangorTalk, or MDC `cmmfulo4r018bnz07py4q9t09`, GPL-3.0-or-later. 8 sessions are held out (herring1, maria1, maria2, maria16, maria18, maria19, sastre1, zeledon1); the other 48 are used for training.
   - Utterance table `ujaran.tsv` (session, speaker, start ms, end ms, text), used by every training job: put the corpus CHAT files in `miami/chat/*.cha` (56 sessions) and run `python training/data_prep/parse_cha.py` from the parent folder. Expected result: 46,175 utterances, 56 sessions, 25.1 h; md5 `afdefb553a0b2b4cdc7cb41f759fb5e3` (re-checked on 7 Oct 2026 from a fresh run; identical to the copy used by all jobs). Copy it into each job folder (`$JOB/ujaran.tsv`).
   - Competition dev set: training data of r3ft, and the evaluation set of every stage. Aggregate statistics of it (no audio or text) also set the targets of DS-3:
     the language-mix profile of the generated text (`teksg_es`); the speech rate, pauses, voiced ratio, brightness and voice-note codec chain of the difficulty step (`kesulitan_es`, `sesuaikan_audio.py`); and the difficulty level itself, calibrated so that the WER of an Omni model on DS-3 matches its WER distribution on the dev set (rule in the header of `kesulitan_es.sh`; result `K=g1`).
     The dev speech rate (median 2.20, p90 2.94 words per second) was also used to check that the inference duration guard (4 words per second, set on Bangor proxy data; `submission/inferensi.py`) is safe.
   - DS-3: download from MDC (https://mozilladatacollective.com/datasets/cmw3utp0g005b06modoh1r9cp); it contains the TTS speech before voice conversion (see step 1).
1. **DS-3.** Full pipeline from scratch:
   - `teksg_es` — gpt-oss-20b, 360 × 12-turn conversations, gate on language-mix statistics;
   - `synaudio_es` — Qwen3-TTS VoiceDesign → Base clone, round-trip ASR QC with WER ≤ 50 %;
   - `vc_es` — kNN-VC, top-k 4, 180–480 s matching set per Bangor speaker;
   - `kesulitan_es` — timing, echo level g1, noise, voice-note codec;
   - `saring_es` — remove utterances converted toward child speakers.

   **Rebuilding the training copy from the MDC release** (skips the first two jobs):
   1. `python training/jobs/vc_es/ds3_dari_mdc.py <extracted ds3_synthetic_es_en_no_vc/> train_synaudio_qc.jsonl` rebuilds the TTS manifest. Checked on 7 Oct 2026: identical to the original manifest of run `synaudio_es 20260924T0515a2` for all 2,233 clips (audio name, text, duration, conversation, turn role, persona).
   2. `vc_es` with **`UMUR_MIN=0`** and `TOPK=4`, as in the original run `20260924T0845vc`. The script default was later changed to 18, which removes the child-speaker pools and changes the persona → speaker assignment. With 0 there are 63 pools, and the assignment (CRC32 of the persona name) reproduces the original targets for 2,233/2,233 clips (checked on 7 Oct 2026).
   3. `kesulitan_es` with `K_TETAP=g1`. Every random choice in `sesuaikan_audio.py` is seeded from the clip name, so timing, echo and noise are reproduced. Background voices are drawn from the converted pool; in the original run that pool also held 86 utterances that step 4 removed, so the background mixture of some clips can differ.
   4. `saring_es` — nothing to remove here (the MDC release already excludes those utterances).
   The job scripts read and write `$LIT_STORE` (see *How a job runs*): put the inputs of each step there under the keys the scripts use.
2. **Qwen3-ASR.**
   - r2: `training/qwen_r2/miami_sft_r2.sh` + `qwen3_asr_sft.py` (Apache-2.0, Qwen team), from the base Qwen3-ASR-1.7B. Run `bash training/qwen_r2/miami_sft_r2.sh` after step 0 (copy `ujaran.tsv` into `training/qwen_r2/`); it builds its two venvs in `$LIT_DATA/lomba` if missing and stores the checkpoint under `$LIT_STORE/lomba/juara_miami_r2/`, where `r3_es` reads it. Its validation decode needs `lomba/miami/miami_val_paket.tar.gz`, which is not in the release inputs; without it that decode is skipped. Bangor clips ≥ 0.8 s with no word-count filter (34,104 training clips + 150 held out), target prefix `language English<asr_text>`, lr 2e-5, batch 8 × grad-acc 4, 3 epochs, save/eval every 600 steps → `checkpoint-3198`.
     `miami_sft.sh` is the r1 script (clips ≥ 2 s and ≥ 2 words, 4 epochs → `checkpoint-1736`; it stores its checkpoint under `lomba/juara_miami/`). The r2 copy was edited on the training VM and not archived, so `miami_sft_r2.sh` was reconstructed from it on 14 Nov 2026 and checked against the r2 checkpoint: its `training_args.bin` gives the arguments (output dir, 3 epochs, save/eval steps 600; all other values equal r1), and only the filter above yields exactly the 3,198 optimizer steps of `checkpoint-3198` (keeping the 2-word filter would give 31,649 clips and 2,970 steps). The changes from r1 are the clip filter, the number of epochs, the save/eval interval and the output names.
   - r3: `r3_es`. Init r2, 2,540 Bangor windows of 15–40 s (22.3 h), 1 epoch, lr 1e-5.
   - r3ft: `r3ft_es`. Init r3, competition dev set (155 clips), 3 epochs, lr 3e-5, KL regularisation to r3.
3. **Whisper-FT** (`whisperft_es`, checkpoint 450):
   - Model: openai/whisper-large-v3 + LoRA r32/α64 on encoder layers 8–31 and the decoder.
   - Training: lr 6e-5, batch 32, 450 steps. 50 % of targets are timestamped, and the language token is drawn at random from es/en.
   - Data: Bangor windows of 2–29.5 s (3,747 windows, 17.8 h) + DS-3 (2,079 clips ≤ 29.5 s).
   - Output: merged and converted to CTranslate2 float16.
4. **Parakeet-FT** (`parakeetft_es`):
   - Training: nvidia/parakeet-tdt-0.6b-v3, 500 steps, lr 5e-5, NeMo/Lightning, same data as Whisper-FT.
   - Export: `EKSPOR=500` writes the no-NeMo runtime used by `submission/parakeet_rt.py`. Equivalence was checked against NeMo decoding.
5. **Qwen3-Omni** (`omni_es` → `omnipak_es`):
   - LoRA: r64/α64 on attention q/k/v/o (text and audio tower), plus MoE expert projections at rank 8/α16 via `target_parameters`. Dropout 0, lr 1e-4, 1 epoch, batch 2 × 8, seed 20260913.
   - Data: Bangor 15–40 s windows (2,540) + DS-3 (2,233).
   - Packaging: merge, then FP8_DYNAMIC via llm-compressor. Dev WER is checked in vLLM 0.23.
6. **Cohere Transcribe** (`cohereft_es` → `cohrt_es`):
   - Base weights: the jobs download the public ungated copy `evewashere/cohere-transcribe-03-2026-ungated` and stop unless `model.safetensors` has the sha256 of the official release `CohereLabs/cohere-transcribe-03-2026` (`987bd3e141c7bfdb5a78f5db11397ee7737308357e6cc0a3f36a4979b158137a`; checked 2 Oct 2026: all 5 large files identical). The official repository (gated, automatic approval) can be used instead.
   - Full fine-tuning: 600 steps, AdamW lr 1e-5 cosine with 30 warm-up steps, batch 16 × 2, fp32 master weights with bf16 autocast, gradient clip 1.0.
   - Augmentation: noise (SNR 10–30 dB), gain (±6 dB) and tempo (0.9–1.1).
   - Data: 5,826 rows (26.3 h) of Bangor windows + DS-3.
   - The loss is computed from the logits, because the native forward pass in transformers 5.8.1 shifts labels a second time.
   - Conversion: the final checkpoint is converted to the official bf16 layout and validated in vLLM 0.23 (Δ WER +0.02 vs HF; 150/155 hypotheses identical).
7. **Ensemble weights:** `harness/ganti_whisperft.py` (the K6 block for the Cohere weight) together with the evaluators in `harness/`. The chosen weights are fixed in the inference code (`submission/inferensi.py`: Qwen 0.45, Whisper 0.22, VibeVoice 0.08, Omni 0.25; Parakeet 0.12 and Cohere `LIT_W6` = 0.06 as in the table above), so no training step needs this one. The evaluators read the outputs of earlier jobs (`eval_es`, `whisper_es`, `foldens_es`) that are not in this release, so the selection itself cannot be rerun from it.
8. **Packaging:** `training/jobs/kemas_es/kemas_es.sh`, mode `COH_B2`, run `20261001T2035k15`.
   - Starts from the v14t zip and replaces `inferensi.py` (= `inferensi_v15.py` with default `LIT_W6=0.06`). Each packaging mode builds on the zip of the previous version (`ZIP_B2`, v12 → v13 → v14t → v15), so rebuilding v15 from scratch means running those modes in turn. The finished archive is on Hugging Face (below). The vendored VibeVoice code is taken from `submission/vv_kode/`.
   - Adds `tahap_cohere.py`, `pak16.py` and the Cohere assets, compresses the large bf16 weights with pak16, and runs the official image.
   - Check: offline re-assembly of the ROVER output from the dumped candidates is identical on 155/155 clips.

**Weights:** the exact submitted archive `submission_v15.zip`
(56,467,769,401 bytes, sha256 `fb40c7c43bb65b36cd53eea427a85c358bb9541dfe21fe297fd5f3b528654439`) holds all weights.
It is not included in this repository. To get the weights, retrain the models with the steps in "Run training". `weights/MANIFEST_v15.json` also records the sha256 of the weights restored at start-up.

## Run inference

**Requirements.** Linux x86-64; 1× NVIDIA GPU with 80 GB or more (the organisers ran it on 1× A100 80 GB). We re-ran these steps on a fresh A100 80 GB machine on 8 Oct 2026, with the archive downloaded from the Hugging Face repository: development-set WER 0.0677 (0.0687 in our packaging test on an RTX PRO 6000; one model of the ensemble was fine-tuned on the development set, so this checks reproducibility, not accuracy on unseen data; vLLM output depends slightly on the GPU and batch order). Renamed 44.1 kHz stereo WAV copies of two development clips and a recording longer than one minute were also transcribed: one copy gave the same transcript as the original clip, the other differed only in its first word; NVIDIA driver with CUDA 13 and the NVIDIA Container Toolkit; Docker; about 200 GB of free disk (image 30.3 GB on disk, archive 56.5 GB, extracted archive ≈ 57 GB, restored weights). No network is needed while it runs.

**Steps** (from a fresh machine):
```bash
# 1. official runtime image (GPU)
git clone https://github.com/drivendataorg/lost-in-transcription-runtime
cd lost-in-transcription-runtime
git checkout 3087188064          # latest commit as of October 2026 (the runtime itself last changed in a3540ce, 9 Sep 2026)
IMG=lostintranscriptionprodacr.azurecr.io/lost-in-transcription-competition:gpu-latest
docker pull $IMG                 # = tag gpu-a3540ce7e72f0c65ef8dfbbe84003f82caa80395; image ID (config) sha256:c4d74c717cda0ea3d481acb9ae766c5eff70c7d36b32f6d256221bd55139e67c
#    manifest digest sha256:7a311286889722f5867c4c44b76b4d5a2416b0a4303210d4f01d9aae0440ae3e (Docker with the containerd image store shows this as IMAGE ID)
#    about 9.6 GB to download (one 7.6 GB layer); the registry can be slow, so the pull may take more than an hour.
#    The registry has no ":latest" tag (checked 7 Oct 2026), although the runtime justfile names one.
#    If the registry is no longer available: docker build runtime/ --platform=linux/amd64 --target runtime --tag $IMG

# 2. the exact winning archive: code + all weights
cp /path/to/submission_v15.zip .   # the submitted archive (not included in this repository)
sha256sum submission_v15.zip     # fb40c7c43bb65b36cd53eea427a85c358bb9541dfe21fe297fd5f3b528654439
mkdir -p submission && mv submission_v15.zip submission/submission.zip
chmod 777 submission           # the container runs as user runtimeuser (uid 1000) and writes submission.csv and log.txt into this folder

# 3. audio to transcribe
mkdir -p data/data/clips
cp /path/to/audio/* data/data/clips/
#    data/data/test_metadata.csv  with header line  audio_filename  and one file name per line (see "New data")

# 4. run (GPU)
docker run --rm --gpus all --shm-size=8g --network none \
  --mount type=bind,source="$PWD/data/data",target=/code_execution/data,readonly \
  --mount type=bind,source="$PWD/submission",target=/code_execution/submission \
  $IMG
```
- **Do not use `just pull` / `just run`** from the runtime repository: `just run` starts the container **without `--gpus`** (and `main.py` needs a GPU), and both use the tag `:latest`, which the registry does not have.
- If `submission/` is not writable by uid 1000 (for example when it was created by root), the run fails at the very end with `cp: cannot create regular file './submission/submission.csv': Permission denied`; this is why step 2 makes it writable.
- The container unzips `submission/submission.zip` into `/code_execution/src` and runs `python src/main.py` (`/entrypoint.sh`).
- **Output:** `submission/submission.csv` with the columns `audio_filename,transcript`, one row per input file, in input order; the platform log is `submission/log.txt`.

**New data** (any clip, in or out of the test set):
- Put the audio files in `data/data/clips/`. Any format and length that `librosa` can read works (the competition audio is mp3). Audio is converted to 16 kHz mono internally.
- `data/data/test_metadata.csv` needs only the column `audio_filename` (the file name inside `clips/`); other columns are ignored. If a `submission_format.csv` is present, its `audio_filename` column is used instead.
- Example for a folder of files: `(echo audio_filename; ls data/data/clips) > data/data/test_metadata.csv`.
- No retraining, no manual input and no network are needed. Every clip is processed independently.
- Time: on the organisers' A100 80 GB the 592 test clips took 5.6 min to unzip plus 90.3 min for `main.py` (see Hardware); `main.py` has a 115-minute budget planner and skips the lowest-priority lane if the budget would be exceeded.
- For inputs much larger than the test set, raise the budget by adding `-e LIT_BUDGET_MIN=<minutes>` to `docker run`; otherwise lanes that would exceed the budget are skipped (the output stays complete, with fewer models).
- **Start-up:** restores the pak16 assets (≈ 40 s) and the r3ft delta (≈ 10 s), then runs the lanes in priority order:
  1. r3ft greedy and beam
  2. Omni with tempo TTA
  3. Cohere
  4. Parakeet
  5. Whisper es
  6. VibeVoice
  7. Whisper auto
  8. r3 beam
- **Assembly:** the final ROVER runs on CPU in parallel. If ROVER passes its deadline, the MBR fallback is used.
- **Pitfalls we hit:**
  1. Platform log limit of 500 lines: the main wrapper silences library output.
  2. vLLM requires spawn and a `__main__` guard for Cohere, so Omni and Cohere run as subprocesses.
  3. Archive size: we kept the archive at or below 62 GB, the largest size we had seen the platform accept (a 71.6 GB archive had failed there); lossless pak16 compression and the r3ft delta made six families fit (56.5 GB).
  4. Omni repetition loops: handled by loop collapse.
  5. Rare beam hallucinations on long clips: handled by the duration guard and ≤ 12 s cuts above 60 s.
