# Lost in Transcription — Spanish–Nahuatl track — solution of submission id-3313 (#1 on the final private leaderboard)

- **Participant:** inyongkhafid (individual)
- **Winning submission:** `id-3313` ("v35"). Private leaderboard WER **0.2984** (#1). Public 0.3094.
- **Submission archive:** `submission_nah_v35.zip`, 39,727,877,086 bytes, sha256 `d1675fa7d363d71435168bac3e223f4c8a553644e818d54de52825d67e4d91bc`.
- **Licence:** MPL-2.0 for our code. Third-party components are listed in `THIRD_PARTY_NOTICES.md` and `NOTICE`.

---

## Summary

The system combines **four recognisers built on Meta's Omnilingual ASR 7B models** with **word-level ROVER**, run separately on each clip.

| # | Member | Base (licence) | Our training |
|---|---|---|---|
| 0 | LLM decoder, seed 1 | `omniASR_LLM_7B_v2` (Apache-2.0), ported to Hugging Face format (`omni_hf.py`) | encoder LoRA (r32/α64) + full decoder fine-tune on dev × 5 + 2,000 Highland Puebla (OpenSLR 92) replay clips |
| 1 | LLM decoder "AA" | same | as member 0, plus replay from Tetelancingo, Zacatlán–Tepetzintla and Western Huasteca (10,219 training rows in total) |
| 2 | LLM decoder "C2" | same | as member 0, plus Tetelancingo replay (5,396 training rows in total) |
| 3 | CTC + 4-gram LM | `omniASR_CTC_7B_v2` (Apache-2.0) | LoRA + CTC head on dev × 5 + 2,000 OpenSLR 92 clips; KenLM 4-gram (pyctcdecode, beam 64, α 0.3, β 0.5) |

**Variety handling.** A small linear classifier on encoder features first predicts each clip's variety: Highland Puebla, Western Huasteca or
Western Sierra Puebla. Each LLM member decodes the clip with the language codes of the two most likely varieties. It keeps the
higher-scoring transcript, provided that transcript's length stays within 0.7–1.4× of the first one.
**Combination.** Word-level ROVER over the three LLM members and the CTC member (CTC weight 1.5; member 0 is the alignment pivot).
**Pre-processing.** 16 kHz mono; long clips are split at silences. **Post-processing**, deterministic and per clip:
- mapping of OpenSLR-92 spelling conventions to the competition convention;
- conversion of Nahuatl words to the competition orthography, with Spanish words kept as they are (Spanish word list from Tetelancingo +
  `wordfreq`);
- restoration of proper-noun capitalisation;
- repetition clean-up;
- the official text normaliser.

No test statistics are shared across clips, and nothing is trained on test data.

## Data

| Source | Use | Licence / status |
|---|---|---|
| Development set, Nahuatl–Spanish (competition data, MDC `cmtan0jl3006dnr07hp1a9p2b`) | every member (× 5), LM text (× 3), LID | competition data |
| Western Sierra Puebla / Tetelancingo (competition data, MDC `cmhkl8z2a007rnr07p9bm5kmz`) | replay (members 1, 2), LM text, LID, Spanish word list | competition data |
| Highland Puebla Nahuatl, OpenSLR 92 (J. D. Amith) | decoder initialisation, replay in every member, CTC, LM text, LID | CC BY-NC-SA 3.0 + written permission of the owner for this competition; being published on MDC by the owner together with MDC staff (link to follow) |
| Zacatlán–Tepetzintla ASR (J. D. Amith, MDC `cmls27zfd0043ma07mxvsz8zg`) | replay in member 1 (2,000 clips) | owner's competition licence |
| Western Huasteca / Hidalgo (J. D. Amith) | replay in member 1 (2,644 clips) | owner's competition licence; being published on MDC by the owner together with MDC staff (link to follow) |
| `wordfreq` (Spanish frequencies) | Spanish word list in post-processing (not training data) | CC BY-SA 4.0 (attribution in `NOTICE`) |

Counts are taken from the training logs (see *Run training*). No synthetic speech, voice cloning or pseudo-labels are used.

## Setup

**Inference** uses the official runtime image (Python 3.12, torch 2.11 + CUDA 13.0, plus `pyctcdecode 0.5.0` and `kenlm 0.3.0` provided by
the runtime; every package version is pinned in `runtime/pyproject.toml` and `runtime/uv.lock` of the runtime repository, commit `3087188064`). No extra packages and no network are needed. **Training** environments: no pip freeze was saved for the Nahuatl runs. The job
scripts pin torch 2.8.0 + cu128, torchaudio 2.8.0 and transformers 4.57.6, plus pyctcdecode 0.5.0 and kenlm 0.3.0 for the CTC/LM stage. The other
packages (safetensors, sentencepiece, soundfile, numpy, librosa, pyarrow, pandas, jiwer) were installed unpinned at run time. The pins are in
`env/requirements_pinned.txt`. The scripts in `jobs/` are the latest versions; byte-identical copies of the code of every run that produced the
submitted models are in `jobs/original_runs/<stage>_<RUNID>/` (see *Run training*). `env/fairseq2_reference_20260902__freeze-omni.txt` is the
environment (fairseq2 0.6, omnilingual-asr 0.2.0, torch 2.8.0) that produced the reference outputs used to check the Hugging Face port.

## Hardware

Training ran on rented cloud GPUs (Verda, Finland). Times are wall-clock per run, including setup.

| Stage | Machine | Time |
|---|---|---|
| Decoder initialisation on OpenSLR 92 (3 Sep, run `20260903T050139`) | 1× RTX PRO 6000 96 GB | 1.0 h (decoder only, on encoder features cached by the preceding runs) |
| Member 0 (final, seed 1) | 2× RTX PRO 6000 96 GB | 0.4 h |
| Member 1 "AA" (final) | 1× H200 141 GB | 0.8 h |
| Member 2 "C2" (final) | 2× RTX PRO 6000 96 GB | 0.5 h |
| CTC member + KenLM | 1× RTX PRO 6000 96 GB | 0.4 h |
| Packaging (CPU) + replica test in the official image | CPU instance + 2× A100 80 GB | 2.6 h + 1.8 h |

**Inference:** 1× A100 80 GB. Our replica test in the official image ran the 1,235-clip test-size set in **3,791 s**.

## Run training

All stages are shell jobs in `jobs/`. Each takes a `RUNID`, writes a `DONE`/`FAIL` marker and reads its settings from environment variables. The scripts in `jobs/` are the latest versions: after the original runs some of them gained options for later experiments, which default to the original behaviour in the cases we checked. Byte-identical copies of the code of every run that produced the submitted models are in `jobs/original_runs/<stage>_<RUNID>/` (the files of this repository as they were at that run, taken from the per-run snapshots; code only).

**How a job runs.** Run the jobs as a normal user (no root, no sudo) on Linux x86-64 with an NVIDIA driver and CUDA (GPU phases). The jobs change nothing outside two folders that you create and export first:
```bash
export LIT_DATA=$HOME/lit_data     # working folder: venvs, model caches, unpacked data, checkpoints, logs (several hundred GB)
export LIT_STORE=$HOME/lit_store   # local stand-in for the bucket of the original runs: inputs below, and every job's outputs
export LIT_ENV=$HOME/lit_env_sp-nh # this solution's toolchain: uv-managed Python 3.12.3, ffmpeg/ffprobe 6.0, cmake 3.28.3
mkdir -p "$LIT_DATA" "$LIT_STORE"
bash env/setup_env.sh               # once; needs uv (https://docs.astral.sh/uv/getting-started/installation/), installs only into $LIT_ENV
RUNID=<id> <settings> bash jobs/<stage>/<job>.sh     # e.g. RUNID=r1 PHASE=prep bash jobs/ft_omni/k_ft_omni.sh
```
- Each job sources `jobs/lit_env.sh`. Where the original runs used `aws s3 ...` on a private bucket, the jobs now call `lit_s3` (`jobs/lit_store.py`), with the same arguments; the jobs name store locations as `$LIT_STORE/<key>` (the keys of the original bucket; an `s3://<bucket>/<key>` argument is mapped to the same local file). `LIT_DATA` and `LIT_STORE` must not contain spaces. Outputs, logs (`$LIT_DATA/logs/<job>_<RUNID>.out`) and the `DONE`/`FAIL` markers (`$LIT_STORE/lomba/nah/v2/markers/`) go there too; a job never writes into this repository.
- The jobs create their own Python venvs under `$LIT_DATA` from `$LIT_ENV`'s Python (`uv venv`) and install their packages there with pip (pins in `env/requirements_pinned.txt`); `env/setup_env.sh` provides Python 3.12.3 with its headers, `ffmpeg`/`ffprobe` and `cmake` (pinned wheels in `env/tools_requirements.txt`). The jobs **check** the other system tools and stop if one is missing; they do not install them. Needed from the operating system: `build-essential` (gcc, g++, make), `unzip`, `curl`, `flock` (util-linux); for the KenLM build in `k_ctc7b.sh`: `libboost-program-options-dev`, `libboost-system-dev`, `libboost-thread-dev`, `libboost-test-dev`, `libeigen3-dev`, `zlib1g-dev`, `libbz2-dev`, `liblzma-dev`; for `k_hidalgo_unduh.sh`: `aria2`; for the packaging jobs in `jobs/kemas_v2/`: Docker usable by your user with the NVIDIA Container Toolkit, and `zip`.
- The jobs read some files from their own job folder. Included: `omniASR_tokenizer_written_v2.model` (official omniASR tokenizer, Apache-2.0), `omni_hf.py` (same file as `src_v17/omni_hf.py`), `score_official.py` (the organisers' scoring script, `score.py` of the runtime repository), `cache_fitur.py`, `peta_v2.tsv` and the word lists `leksikon_spa.json`, `leksikon_nah.json` and `spa_kuat.json` (`jobs/ft_omni/`; copies of the files in `src_v17/`. `konvensi.py` reads them to convert the training text to the competition spelling; without them it rebuilds them from Tetelancingo and `wordfreq`, which the job environments do not install); `omniASR_tokenizer_written_v2.model` and `ref_20260902T1330/info.json` (`jobs/port_omni/`). `k_ft_omni.sh` and `k_ctc7b.sh` take `dev_metadata.tsv` from `dev16k.tgz` (see Inputs); a copy in `jobs/ft_omni/` is used instead if present. Not in this repository (the cloud launcher copied them there): `daftar_fold_speaker.json` (`jobs/ft_omni/`); `zaca_url.txt` (`jobs/amith/`, the MDC download URL); `runtime_repo.tgz` (a tarball of the runtime repository) and the package source folder `src_v17/` (copy of `jobs/ft_omni/src_v17/`) (`jobs/kemas_v2/`).
- The original runs used one disk per stage. Run the jobs one at a time, and use a separate `LIT_DATA` for the packaging jobs in `jobs/kemas_v2/` (`SAPU_VOLUME=1` there deletes training files from `LIT_DATA`).
- **Run member 2 "C2" last** among the jobs that read the training parquet (`k_ft_omni.sh` phases, `k_ctc7b.sh`), or give it its own `LIT_DATA`. Its `SLR_KECUALI_S3` step changes `$LIT_DATA/ds/ds_campur` in place: it removes the held-out OpenSLR 92 speakers and deletes the Tetelancingo test split (the original runs had one disk per chain, so this did not matter). To run other jobs after it, delete `$LIT_DATA/ds/ds_campur` first; the next job unpacks it again from `paket_latih.tar.part*`.
- The `rantai_*.sh` scripts run their steps one after the other on this machine and read each step's marker before the next step.

**Inputs** (bucket keys as read by the jobs; put each at `$LIT_STORE/<key>`):

| Key | Content | How to obtain it |
|---|---|---|
| `lomba/nah/dev16k.tgz` | `dev16k/<id>.wav` (337 clips, 16 kHz mono) + `dev_metadata.tsv` | competition dev set (MDC `cmtan0jl3006dnr07hp1a9p2b`): `ffmpeg -i clips/<id>.mp3 -ar 16000 -ac 1 dev16k/<id>.wav` for every clip, `metadata.tsv` copied as `dev_metadata.tsv`. Checked on 7 Oct 2026 against our archived copy: 337/337 wav files byte-identical (ffmpeg 4.4.2), metadata identical. |
| `lomba/nah/dev_mp3.tgz` | the dev set as downloaded (`nahuatl_dev/metadata.tsv`, `nahuatl_dev/clips/*.mp3`) | competition dev set (packaging test only) |
| `lomba/prep_nhi/paket_latih.tar.part{0,1,2}` | parquet dataset `ds_campur` (columns `text`, `audio_bytes` FLAC, `corpus`, `split`, `audio_size`): OpenSLR 92 train + Western Sierra Puebla (Tetelancingo) train, Tetelancingo test as `split=dev` | see "Training data preparation" below; the tar is split into 4 GiB parts |
| `lomba/prep_nhi_v2/ds_campur_v2/` | the same OpenSLR 92 rows with the spelling-convention fixes of `jobs/ft_omni/perbaiki_parquet.py` | used only by `siapkan_eks3.py` to build the held-out list below |
| `lomba/nah/v2/eks/slr_kecuali_20260928.txt` | keys of the OpenSLR 92 utterances of 3 held-out speakers (removed from the replay pool of member 2) | `jobs/ft_omni/eks_data/siapkan_eks3.py` |
| `lomba/prep_amith/ds_amith/version=0/corpus={zaca,hidalgo}/` | Zacatlán–Tepetzintla and Western Huasteca clips in the same parquet layout | `jobs/amith/k_zaca_prep.sh` (run `20260930T160851zp`) and `k_hidalgo_unduh.sh` + `k_hidalgo_prep.sh` (run `20260930T233404hp`), see below |
| `lomba/nah/hf_omni7b/` | `omniASR_LLM_7B_v2` in Hugging Face format | `jobs/port_omni/port_omni.sh` (`port_omni.py`, it reads the fairseq2 checkpoint from `lomba/nah/cache/fairseq2/` and the model configuration `info.json` (required): from `lomba/nah/omni_ref/<REF_RUN>/out/` if present, otherwise the copy in `jobs/port_omni/ref_<REF_RUN>/`; `REF_RUN` defaults to `20260902T1330`, the run we used (the earlier run `20260902T1313` failed and is not used). The reference outputs in `lomba/nah/omni_ref/` only feed a fidelity check, skipped when they are absent). The converted model also ships in the delivered archive as `models/omni7b/` |
| `lomba/nah/omni_ref/<REF_RUN>/out/` (`info.json`, `ref_omni.tsv`, `keys.txt`, `antara_*.pt`) and `lomba/nah/omni_ref/klip/` | optional: reference outputs of the official fairseq2 pipeline for the `port_omni` fidelity check | `jobs/omni_ref/omni_ref.sh` (CPU, fp32) runs the official `omniASR_LLM_7B_v2` on 6 development clips (2 per variety, listed in `jobs/omni_ref/ref_klip.tsv`; put the 16 kHz clips in `lomba/nah/omni_ref/klip/`). Our `info.json` (model configuration), `ref_omni.tsv` and `keys.txt` are included in `jobs/port_omni/ref_20260902T1330/`; `antara_0.pt` … `antara_5.pt` (intermediate tensors for the fidelity check, 51 MB) and the clips are not included. `omni_ref.py` is the file used by that run; `omni_ref.sh` was last saved about two hours after it, and no earlier copy was kept. The third column of `ref_klip.tsv` (the development-set transcript) is left empty; the script does not read it. |
| `lomba/nah/hf_ctc7b/` | `omniASR_CTC_7B_v2` in Hugging Face format | `jobs/ft_omni/port_ctc7b.py` |
| `lomba/nah/volume_arsip/out_ft_azz/decoder_best.safetensors` | decoder initialisation on OpenSLR 92 | step 2 below (run `20260903T050139`) |
| `lomba/nah/volume_arsip/out_lid/{lid.safetensors,lid.json}` | variety classifier (LID) | step 3 below (`lid.json` records its training data) |

**Training data preparation.**
1. Western Sierra Puebla / Tetelancingo (competition corpus): `jobs/data_prep/siapkan_16k.sh` converts the clips to 16 kHz mono (`klip16k/`) and writes `ref_train.tsv` / `ref_test.tsv` from `corpus.tsv`. Put the corpus folder (with `corpus.tsv` and `audios/`) at `$LIT_DATA/lomba-transkripsi/nahuatl/tetelancingo_nahuatl`; `jobs/ft_omni/konvensi.py --bangun` reads `corpus.tsv` from there too (and `--uji-dev` reads `$LIT_DATA/dev_metadata.tsv`).
2. OpenSLR 92: `python jobs/data_prep/parse_eaf.py <ELAN folder> full_eaf.tsv` reads the ELAN transcripts; `python jobs/data_prep/potong_v2.py <ELAN folder> <session wav folder> <out>` cuts 2–30 s utterances with at least 2 words into 16 kHz clips (`klip_slr92/`, `ref_slr92.tsv`). Use the Tetelancingo corpus folder of step 1 as `<out>`, so that one folder holds what step 3 reads. Run the Python steps with a job venv that has `soundfile`, `numpy` and `pyarrow` (e.g. `$LIT_DATA/venv`, made by `k_ft_omni.sh PHASE=prep` or any `uv venv` from `$LIT_ENV`), and with `$LIT_ENV/activate.sh` sourced so that `ffmpeg` is on `PATH`.
3. `python jobs/ft_omni/parquet_campur.py <base>` builds `ds_campur` from these folders. Our package was written by a streaming variant of this script that wrote smaller files to fit in memory; that variant was not kept, so a rebuild follows the same rules but we have not checked it row by row against our package. These three scripts are byte-identical to the copies archived with the package. Then pack the dataset as the store key the jobs read: `tar cf paket_latih.tar -C <base> ds_campur`, split it into three parts (`split -n 3 -d -a 1 paket_latih.tar $LIT_STORE/lomba/prep_nhi/paket_latih.tar.part`), which gives `paket_latih.tar.part0`, `part1`, `part2`.
4. OpenSLR 92 text fix ("convention v2", used by member 2 through `SLR_KECUALI_S3`): `python jobs/data_prep/peta_v2.py <ELAN folder> jobs/ft_omni/peta_v2.tsv` (needs `parse_eaf.py` in the same folder) maps every OpenSLR 92 utterance text, keyed by (text, audio size), to its v2 text: the ELAN "Turns" tier (speaker names) is flagged for removal, truncated-word markers `word...` are kept, comments are removed. From the 738 ELAN files it writes 130,168 rows (19,971 Turns rows) with sha256 `d63ff2f05445c742e9e76dcd5b1c5b33516d2a4430aa76e8575f20f98beb8b4c`; we re-ran it on 14 Nov 2026 and the output was byte-identical to the file used in run `20260909T133328g`, which is included as `jobs/ft_omni/peta_v2.tsv`. `PHASE=prep2` then applies the map to `ds_campur` (`jobs/ft_omni/perbaiki_parquet.py`) and writes `ds_campur_v2` (109,528 rows; 19,587 Turns rows dropped). `peta_v2.tsv` contains text of the OpenSLR 92 transcripts (J. D. Amith et al., CC BY-NC-SA 3.0) and is under that licence, not MPL 2.0.
5. Amith corpora: `k_zaca_prep.sh` takes the MDC download of Zacatlán–Tepetzintla (`zacatlan_asr.tar.gz`, 828,349,458 bytes; the job checks this size. The MDC release of November 2026 is 831,463,480 bytes and names the audio column `audio_path`: run it with `UKZ=831463480`, the clip counts then differ from the submission's); `k_hidalgo_unduh.sh` downloads the Western Huasteca audio published by the owner (`http://www.balsas-nahuatl.org/MDC-challenge/Western-Huasteca-Nahuatl-audios.zip`, 61,504,920,688 bytes) and `k_hidalgo_prep.sh` adds the owner's transcriptions (zip received from J. D. Amith on 1 Oct 2026, sha256 `864056d7e7550335…`). Spelling is mapped to the competition convention by `latih_encoder.amith_ke_lomba` / `hidalgo_ke_lomba` (`BUANG_EJ=1` drops the fillers *eh/ej*).

`k_ft_omni.sh` caches the frozen-encoder features with `jobs/ft_omni/cache_fitur.py` (`PHASE=cache`, and as the first half of `PHASE=all`); `PHASE=lid` and the decoder training read that cache. `jobs/ft_omni/cache_fitur.py` is the latest version (9 Sep 2026) plus two later changes. On 14 Nov 2026: since 28–29 Sep `k_ft_omni.sh` also passes `--kapital` and `--replay-acak` to it, and the cache stage was not run again after that, so the script did not accept them; it now accepts both (`--replay-acak` only matters for the encoder stage; `--kapital` other than 0 is refused). On 18 Nov 2026 (release fix): `--elipsis 1` and `--selaras 1` had no effect, because `main()` set them as local variables; they now apply. With its defaults (`--elipsis 0 --selaras 0`, no `--semua-tet`) it writes the same training targets as the 3 Sep version used by the decoder initialisation; the 4 Sep version used for the LID cache only adds `--semua-tet`. The exact copies used by those runs are in `jobs/original_runs/decoder_init_20260903T050139/`, `…/lid_cache_20260904T000611/` and `…/lid_20260904T001241/`.

**Training stages and the settings of the original runs** (`jobs/ft_omni/k_ft_omni.sh` unless noted; settings not listed are script defaults):

| Stage | Original RUNID | Settings |
|---|---|---|
| Decoder initialisation on OpenSLR 92 | `20260903T050139` | `PHASE=all` (encoder features cached; decoder trained on 29,128 OpenSLR 92 clips after a 7–22 characters-per-second filter, lr 2e-5, 3 epochs, best epoch 2 → `out_ft_azz`) |
| Feature cache for the LID | `20260904T000611` | `PHASE=cache SEMUA_TET=1` on the volume of the decoder-initialisation run: keeps its 68 cached shards and adds the remaining Tetelancingo clips (1,667, set `tetplus`) |
| Variety classifier (LID) | `20260904T001241` | `PHASE=lid RESET_LID=1 N_SLR=3000 N_TET=3000` (`jobs/ft_omni/lid_dialek.py`; the script default is `N_TET=1500`) on that cache: dev 337 + OpenSLR 92 3,000 + Tetelancingo 2,671 clips, as recorded in `lid.json` |
| OpenSLR 92 text fix (`ds_campur_v2`) | `20260909T133328g` | `PHASE=prep2` with `jobs/ft_omni/peta_v2.tsv` (data preparation step 4) |
| Member 0 (seed 1) | `20260920T174849` | `PHASE=finalenc SUF=_s1 SEED_RUN=1 LORA_R=32 LORA_ALPHA=64 LR_LORA=2e-4 LORA_SASARAN=q_proj,k_proj,v_proj,out_proj,feed_forward.intermediate_dense,feed_forward.output_dense AUG=0.8 AUG_EQ=1 SELARAS=1` (replay: 2,000 OpenSLR 92 clips) |
| Member 2 "C2" | `20260928T113730a` | `PHASE=finalenc SUF=_c2 SEED_RUN=1 LORA_R=32 LORA_ALPHA=64 LR_LORA=2e-4 LR_DEC=1e-5 EPOCHS_ENC=1 LORA_SASARAN=(as above) ELIPSIS=0 VER_JAGA=v8 AUG=0.8 AUG_EQ=1 SELARAS=1 REPLAY_CORPUS=slr92:2000,tetelancingo:2000 REPLAY_ACAK=1 SLR_KECUALI_S3=$LIT_STORE/lomba/nah/v2/eks/slr_kecuali_20260928.txt` |
| Member 1 "AA" | `20261001T012836aafin` | `PHASE=finalenc SUF=_aa SEED_RUN=1` + the LoRA settings above + `AUG=0.8 AUG_EQ=1 SELARAS=1 REPLAY_CORPUS=slr92:2000,tetelancingo:2000,zaca:2000,hidalgo:3000 REPLAY_ACAK=1 BUANG_EJ=1` (`jobs/ft_omni/rantai_aafin.sh`) |
| CTC member + KenLM | `20260929T020926ctcfin` | `jobs/ft_omni/k_ctc7b.sh PHASE=final` (`rantai_ctcfin.sh`); LM: `lmplz -o 4 --discount_fallback` |
| Packaging + test in the official image | `20261001T021452` (prep), `20261001T051903` (run) | original run: `jobs/kemas_v2/rantai_v29cp.sh VER=v35 VER_BASE=v29b GANTI_ANGGOTA=1=<member 1 output>` (`k_kemas_v2.sh`), which started from the previous archive v29b (itself derived from earlier archives back to v2) and replaced member 1. Those archives are not published, so the release builds the package from the stage outputs: `VER=<name> M0=<member 0 finalenc folder> K1=<member 1 finalenc folder> C2=<member 2 finalenc folder> bash jobs/kemas_v2/rantai_v29cp.sh` (finalenc folders are `$LIT_STORE/lomba/nah/v2/k_ft_omni/<RUNID>/finalenc<SUF>`; CTC run from `rantai_ctcfin.sh`; LID from `lomba/nah/volume_arsip/out_lid` or `LID_S3`). The archive root is `src_v17/` (byte-identical to the scored archive) + `LICENSE`; `models/` holds `omni7b/` (`hf_omni7b`), `lid/`, `lora_0..2/` + `dec_0..2/` (members 0, 1, 2), `ctc/`, `dekode.json` and `routing.json` (every variety to `dec_0`, as submitted). `models/FT-NOTES.json` (notes) and `models/lora/` (leftover) are not rebuilt; the inference code reads neither. Not checked by a run. `k_ft_omni.sh PHASE=pack` (early packages from base `v2b`) now stops with a message. |

Every member trains on the 337 dev clips × 5 plus its replay clips. The replay counts in the logs are: member 0 2,000 (OpenSLR 92); member 2 3,711 (2,000 OpenSLR 92 + 1,711 Tetelancingo); member 1 8,534 (2,000 OpenSLR 92 + 1,890 Tetelancingo + 2,000 Zacatlán + 2,644 Western Huasteca).

Weights: the exact submitted archive `submission_nah_v35.zip`
(39,727,877,086 bytes, sha256 `d1675fa7d363d71435168bac3e223f4c8a553644e818d54de52825d67e4d91bc`) holds all weights.
It is not included in this repository. To get the weights, retrain the models with the steps in "Run training". Sizes: four LLM shards (15.6 GB, shared base),
three decoders (2.6 GB each) + three LoRA (0.6 GB each), CTC base (13 GB) + LoRA/head (0.7 GB), LM 78 MB.

## Run inference

**Requirements.** Linux x86-64; 1× NVIDIA GPU with 48 GB or more (the organisers ran it on 1× A100 80 GB; our replica run used 40.5 GB of GPU memory). We re-ran these steps on a fresh H100 80 GB machine on 8 Oct 2026, with the archive downloaded from the Hugging Face repository: development-set WER 0.0957 (our packaging test before submission: 0.0956; the members were fine-tuned on the development set, so this checks reproducibility, not accuracy on unseen data), and renamed 44.1 kHz stereo WAV copies of two development clips gave the same transcripts as the original clips; NVIDIA driver with CUDA 13 and the NVIDIA Container Toolkit; Docker; about 150 GB of free disk (image, archive 39.7 GB, extracted archive). No network is needed while it runs.

**Steps** (from a fresh machine):
```bash
# 1. official runtime image (GPU)
git clone https://github.com/drivendataorg/lost-in-transcription-runtime
cd lost-in-transcription-runtime
git checkout 3087188064          # latest commit as of October 2026 (the runtime itself last changed in a3540ce, 9 Sep 2026)
IMG=lostintranscriptionprodacr.azurecr.io/lost-in-transcription-competition:gpu-latest
docker pull $IMG                 # image ID (config) sha256:c4d74c717cda0ea3d481acb9ae766c5eff70c7d36b32f6d256221bd55139e67c, the image of our replica runs
#    manifest digest sha256:7a311286889722f5867c4c44b76b4d5a2416b0a4303210d4f01d9aae0440ae3e (Docker with the containerd image store shows this as IMAGE ID)
#    about 9.6 GB to download (one 7.6 GB layer); the registry can be slow. The registry has no ":latest" tag (checked 7 Oct 2026).
#    If the registry is no longer available: docker build runtime/ --platform=linux/amd64 --target runtime --tag $IMG

# 2. the exact winning archive: code + all weights
cp /path/to/submission_nah_v35.zip .   # the submitted archive (not included in this repository)
sha256sum submission_nah_v35.zip # d1675fa7d363d71435168bac3e223f4c8a553644e818d54de52825d67e4d91bc
mkdir -p submission && mv submission_nah_v35.zip submission/submission.zip
chmod 777 submission           # the container runs as user runtimeuser (uid 1000) and writes submission.csv and log.txt into this folder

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
- If `submission/` is not writable by uid 1000 (for example when it was created by root), the run fails at the very end with `cp: cannot create regular file './submission/submission.csv': Permission denied`; this is why step 2 makes it writable.
- The container unzips `submission/submission.zip` into `/code_execution/src` and runs `python src/main.py`; `main.py` wraps `inference_impl.py` and keeps the log within the platform limit.
- **Output:** `submission/submission.csv` with the columns `audio_filename,transcript`, one row per input file, in input order.
- **New data** (any clip, in or out of the test set): put the audio in `data/data/clips/` (any format and length that `librosa` reads; converted to 16 kHz mono internally) and list the file names in the column `audio_filename` of `data/data/test_metadata.csv` (other columns are ignored; if that file is missing, `submission_format.csv` is used). No retraining, no manual input and no network; every clip is processed independently.
- Time: our replica run in the official image took 3,791 s (full run) for 1,235 clips on an A100 80 GB.
- `models/lora/` in the zip is a leftover of an earlier package and is not loaded. The runtime only loads `lora_*` and `dec_*`.
