# Lost in Transcription · Indonesian–Javanese track

**University of Hawaii at Manoa — submission id-3228**

Welcome, and thank you for reviewing our work. This package holds everything behind our Indonesian–Javanese submission id-3228: the training and data-preparation code, the inference code exactly as it was scored, and the documents that explain how the pieces fit together.

| | |
|---|---|
| Participant | Samuel Watson (DrivenData user `scwatson`), University of Hawaii at Manoa |
| Submission | **id-3228** — public WER 0.2113, private WER **0.2164** |
| Licence | MPL-2.0 for the code and the fine-tuned weights (`LICENSE`) |
| Last revised | 13 November 2026 |

## Where to find things

| Path | What it is |
|---|---|
| `README.md` | this guide: setup, data, training, inference |
| `reports/` | the twelve write-up answers (PDF) |
| `DISCLOSURE_external_data_and_models.md` | every dataset and model we used, with licences and permissions |
| `training/` | the trainer and the text normaliser |
| `scripts/` | data preparation, weight averaging and packaging |
| `pipelines/` | the step-by-step runners for each training stage, with their run records |
| `submission_src/` | the inference code as it was scored, without the test-set summary in the run log (see §6) |
| `mdc_listings/` | the datasets we prepared for the Mozilla Data Collective (MDC), and where each one stands |
| `weights_share/` | licence notices that accompany the model weights |
| `requirements*.txt`, `MANIFEST_SHA256.txt` | environment pins; a checksum for every file in this package |

Each code folder has a short `README.md` of its own that walks through its files.

## 1. The approach in brief

We fully fine-tune Whisper-large-v3 (1.54 B parameters) in a short curriculum, train three seeds, and average them.

1. **Breadth (stage 1).** One pass over the whole training pool: about 176k rows / 292 h. Every source that is not already voice-note audio (all except Jember and the development set) appears a second time as a 24 kbps Opus "voice-note channel" copy.
2. **Breadth insert (stage 1b).** A short extra epoch over two corpora that became ready late in the competition — the 1,954-segment set of Joseph Errington's Javanese field recordings (6.9 h; stage 1 held 213 segments from an earlier alignment pass of the same recordings) and the MDC corpus ASR Javanese-Lumajang Dialect (9.9 h) — mixed with an equal-size replay sample of stage-1 data.
3. **Focus (stage 2).** One epoch on the data closest to the test speech (Jember ×3 and the development set ×3) together with the other focus corpora: FLEURS, LibriVox, Common Voice, the Lumajang and Semarang TTS sets, OpenSLR 41, Suroboyoan and the pseudo-labelled YouTube tier. This is the focus recipe of our earlier submissions, unchanged.
4. **Soup.** The three seeds (23, 96, 1337) are averaged in weight space in FP32 and cast once to FP16.
5. **Package.** The averaged weights go into an unchanged inference payload: Hugging Face Whisper pipeline, FP16, beam 5, batch 16, 30 s chunks, `language=javanese`, no output post-processing. The payload also carries `model_ind/`, an unmodified whisper-large-v3-turbo for clips tagged `ind`; no test clip has that tag.

**Leaderboard path** (public / private). 3006, the curriculum alone: 0.2143 / 0.2202 → **id-3228, with the breadth insert: 0.2113 / 0.2164**.

**Run time.** The platform's A100 took 1,739 s to transcribe the test set with id-3228; the budget is 7,200 s. In our own rehearsal in the official container, a 2,118-row set of development clips shaped like the test set (46,170 s of audio) took 1,393 s on an H100.

## 2. Setup

**Hardware we used.** Jetstream2 `g5.xl` instances: one NVIDIA H100 80 GB, Intel Xeon Platinum 8468 (20 vCPU), 230 GiB RAM, Ubuntu 24.04.4 LTS, NVIDIA driver 595 (595.99.02 on our main instance). Training one seed needs one H100 (bf16) and about 24 GiB free where the output is written: at the end of training the last checkpoint (6.2 GB of model plus 12.4 GB of optimizer state) and the final model (6.2 GB) exist side by side. Inference is much lighter. The two FP16 models hold 3.1 GB and 1.6 GB of weights; we ran them on an H100, and the platform on an A100.

**Install.** Install these with your system's package manager first: Python 3.12 with its `venv` module and headers, a C compiler toolchain, ffmpeg, libsndfile, git, zip and unzip. Then:

```bash
python3.12 -m venv ~/venv-lit && source ~/venv-lit/bin/activate
pip install -r requirements-min.txt     # what the scripts in this package need
# pip install -r requirements.txt       # alternatively: the fuller freeze of our training environment
```

**Isolated environment (added during the organizers' verification).** Instead of the system packages and `pip` above, `env/setup_env.sh` builds everything in one folder with [uv](https://docs.astral.sh/uv/) and installs nothing system-wide: a uv-managed Python 3.12.3, the packages of `requirements-min.txt` pinned with hashes (`env/requirements-min.lock.txt`), and ffmpeg with libopus from a pinned PyPI wheel (`env/tools_requirements.txt`). Still needed from the operating system: an NVIDIA driver that supports CUDA 13.0, git, curl, tar, zip, unzip and uv.

```bash
export LIT_ENV=$HOME/lit_env_injv      # any empty folder
bash env/setup_env.sh
source $LIT_ENV/activate.sh            # then run the commands below with `python`
```

**Versions.**

| | Training | Inference (official container) |
|---|---|---|
| Python | 3.12.3 | 3.12 (via `uv`) |
| torch / torchaudio | 2.11.0+cu130 | 2.11.0+cu130 |
| transformers | 4.57.6 | 4.57.6 |
| accelerate | 1.12.0 | 1.12.0 |
| librosa, soundfile, numpy | 1.0.0, 0.14.0, 2.3.5 | 1.0.0, 0.14.0, 2.3.5 |

Both requirement files pull the `+cu130` wheels from `https://download.pytorch.org/whl/cu130`; we ran them with NVIDIA driver 595. The inference column is the organizers' runtime (`drivendataorg/lost-in-transcription-runtime`), which `submission_src/` was written against; we pinned the same torch and transformers versions for training so that decoding behaves the same in both places.

**A note on the scripts.** The portable commands are the numbered steps in §4. The code here is our own, prepared for reading and for running on other machines:

- **Unchanged files.** The trainer and the normaliser (`training/`) and `submission_src/asr_engine.py` are byte for byte the files that ran (`submission_src/main.py` too, except that the test-set summary that the scored `main.py` printed (`log_manifest_schema()`) was removed after the competition at the organizers' request; the scored archive still has it), and so are `pipelines/focus/run_jpsbhv.sh`, `native_entry.py` and `model_integrity.py` below their headers. The `README.md` of each folder says where their checksums are recorded.
- **Runners** (`pipelines/arm_E`, `pipelines/stage1_curriculum`). We added comments, split long lines, replaced machine addresses with placeholders such as `${MDC2_HOST}`, and simplified the names of folders, lock files and a few options and labels (`work/arm_E`, `/dev/shm/E`, …). The path fields of the JSON records under `receipts/` carry the same simplified names; their checksums, counts and timings are as recorded. The commands are as they ran. They assume our RAM-disk staging and per-GPU locks, and `package_E.sh` checks the md5 of the packager copy on our machines, so please use §4 to run a stage yourself. The shell runners in `pipelines/arm_E` take the repository root from `LIT_REPO` (default `~/mozilla-data-collective-competition`, as on our machines).
- **Helpers** (`scripts/`, `pipelines/data_prep/`, and the builder `build_stage_manifests.py`). These are stand-alone scripts that take their inputs as arguments. Most are the files that ran. Where a step ran inside a larger job on our machines, the script restates it for one machine (`build_injv_tier.sh`, `filter_tier.py`, `opus_channel_copy.py`, `make_dev_train_manifest.py`, `prepare_lumajang_asr.py`, `errington_repair/run_alignment.sh`). `build_stage_manifests.py`, `package_and_gate.sh` and `errington_repair/common.py` now take as arguments, or from the environment, what was a fixed path, and `pl_arbitrate.py` holds the scoring and the vote that tier80c used. Each header says how the script relates to our run. `run_E.sh` therefore shows the shorter builder call we used.
- **Machine names.** `mdc`, `mdc2` … `mdc7` in the runners and records are our Jetstream2 machines (`mdc` is the main one). They have nothing to do with the Mozilla Data Collective.

**Manifests.** Every training manifest is a TSV with a header and at least `clip<TAB>text`. `prepare_jember.py` writes bare file names in the clip column, which the trainer resolves with `--clips-root`; our other manifests hold absolute paths. `jember_clean.tsv` also keeps the `session`, `start` and `end` columns. `build_stage_manifests.py` (§4, step 2) checks each replay clip at the path as given, so the Jember copies among the `B_stage1_*.tsv` files need absolute clip paths (ours had them). The trainer normalises targets at load time; `--fold-diacritics` folds Javanese diacritics to the competition convention and keeps é. The MDC TTS manifests and Lumajang-ASR are written with every diacritic folded (`prepare_mdc.py --fold aggressive`, the default), so é does not occur in them.

## 3. Data

`DISCLOSURE_external_data_and_models.md` has the full provenance and licence table. In the table below, "rows → kept" gives the rows in a manifest and how many pass the trainer's filters (at most 30 s of audio, 800 characters and 440 tokens of text); the hours column counts the kept rows. The disclosure gives each MDC dataset's catalogue id.

| Manifest | Source | Rows → kept | Hours | Built with |
|---|---|---:|---:|---|
| `jember_clean.tsv` | Jember Javanese Spontaneous Speech (MDC) | 6,467 | 10.16 | `prepare_jember.py --pad 0.15`, then `label_audit.py` ¹ |
| `dev_train/manifest.tsv` | competition development set (MDC) | 372 → 335 | 2.24 | `make_dev_train_manifest.py <dev dir> dev_train/manifest.tsv` |
| `fleurs_jv_train.tsv` | FLEURS `jv_id` (Hugging Face `google/fleurs`) | 2,787 → 2,783 | 10.16 | `prepare_open_manifests.py` ² |
| `fleurs_id_train.tsv` | FLEURS `id_id` | 2,579 → 2,571 | 9.02 | `prepare_open_manifests.py` ² |
| `librivox_train.tsv` | LibriVox-Indonesia (Hugging Face) | 7,061 | 8.61 | `prepare_open_manifests.py` ² |
| `mdc_lumajang/manifest.tsv` | TTS Javanese-Lumajang Dialect (MDC) | 8,450 | 11.50 | `prepare_mdc.py` |
| `mdc_semarang/manifest_noprobe.tsv` | TTS Central Javanese, Semarang (MDC) | 3,481 | 5.87 | `prepare_mdc.py`, then the probe clips taken out ³ |
| `slr41_manifest.tsv` | OpenSLR 41, Javanese TTS | 5,822 | 6.99 | from the corpus's `line_index.tsv` ⁴ |
| `cv_id/manifest.tsv` | Common Voice 26.0 Indonesian (MDC) | 23,276 | 27.73 | from `validated.tsv`, without the clips of the official dev and test splits ⁵ |
| `cv_jv_spont/manifest.tsv` | Common Voice Spontaneous Speech 4.0 Javanese (MDC) | 221 → 185 | 0.99 | from the release TSV ⁵ |
| `suroboyoan_manifest.tsv` | `Jaal047/profanity-speech-suroboyoan` @ `e2f7c810` (Hugging Face) | 300 | 0.72 | from the dataset's train/test folders |
| tier80c | CC-BY YouTube harvest, 96 videos, pseudo-labelled | 981 → 977 | 6.57 | `build_injv_tier.sh` ⁶ |
| podfull | podcasts Hari Minggoean + Homostoria (MDC) | 10,295 | 18.33 | cut at the transcripts' timestamps, 2–30 s ⁷ |
| betawi | Common Voice Spontaneous Speech 5.0 Betawi, train split (MDC) | 620 | 3.46 | from the release TSV ⁷ |
| indo27 | Common Voice Scripted Speech 27.0 Indonesian (MDC): validated clips that are not in `cv_id` | 7,626 | 8.72 | from the release TSV ⁵ ⁷ |
| tts pack | 700 clips from each of six MDC dialect TTS corpora (Bojonegoro, Gresik, Jombang, Lumajang, Multidialect, Semarang); the Lumajang and Semarang clips also appear in their own manifests above | 4,200 | 7.81 | `prepare_mdc.py`, then 700 per corpus ⁷ |
| errington (stage 1) | Errington JJE1 field recordings, an early higher-confidence subset | 213 | 0.97 | an earlier alignment pass ⁸ |
| **Errington v3** (stage 1b) | the same recordings, aligned: 1,833 rows with Prof. Errington's transcripts and 121 with our recogniser's output | 1,954 | 6.90 | `pipelines/data_prep/errington_repair/`, then a refresh of its tiers ⁸ |
| **Lumajang-ASR** (stage 1b) | ASR Javanese-Lumajang Dialect (MDC) | 1,849 | 9.89 | `pipelines/data_prep/prepare_lumajang_asr.py` ⁹ |
| Opus copies (stage 1) | 24 kbps Opus round trip of the 15 stage-1 manifests that are not voice-note audio | 77,912 → 77,860 | ≈ 127.5 | `scripts/opus_channel_copy.py` |

**Notes.**

1. *Jember audit.* `prepare_jember.py` yields 6,653 utterances. `label_audit.py` then sets aside the 186 whose label differs strongly (WER > 0.75) from the decode of one of our early fine-tunes, leaving 6,467. A different reference model can give a different list; the script never removes more than 5 %.
2. *FLEURS and LibriVox.* Download FLEURS with `huggingface-cli download google/fleurs --repo-type dataset --include "data/jv_id/*" "data/id_id/*" --local-dir <fleurs root>` and unpack each config with `mkdir -p <fleurs root>/extracted/<config> && tar xzf <fleurs root>/data/<config>/audio/train.tar.gz -C <fleurs root>/extracted/<config>`. Download LibriVox with `huggingface-cli download indonesian-nlp/librivox-indonesia --repo-type dataset --local-dir <librivox root>`, run `gunzip -k <librivox root>/data/metadata_train.csv.gz` if only the `.gz` is there, and unpack with `mkdir -p <librivox root>/extracted && tar xzf <librivox root>/data/audio_train.tgz -C <librivox root>/extracted`. One call then writes all three manifests: `python scripts/prepare_open_manifests.py --fleurs-root <fleurs root> --librivox-root <librivox root> --out-dir <out dir>`.
3. *Semarang.* `prepare_mdc.py` writes 4,519 clips. 1,038 of them serve as one of our evaluation probes and are taken out of the training manifest, which leaves 3,481.
4. *OpenSLR 41.* One row per utterance (`<wavs dir>/<id>.wav<TAB><text>`), the same convention as `prepare_slr35.py`. The row list is in the full copy `openslr41_javanese` that we uploaded to MDC (see `mdc_listings/LISTINGS_INDEX.md` for its status).
5. *Common Voice.* We trained on the 26.0 Indonesian and Spontaneous Speech 4.0 Javanese releases as downloaded from MDC; those catalogue entries have since been replaced by their successors (Scripted Speech 27.0 Indonesian and Spontaneous Speech 5.0 Javanese). `cv_id` is the 26.0 `validated.tsv` without the clips of Common Voice's own dev and test splits (30,465 → 23,276). `indo27` is the validated clips of release 27.0 that are not in `cv_id`; 7,119 of its 7,626 clips come from those dev and test splits.
6. *tier80c.* `yt_cc_harvest.py` → `segment_long_audio.py` (ffmpeg silencedetect, −30 dB / 0.4 s, segments of about 3–30 s) → `pseudo_label_local.py` with two of our earlier fine-tunes (seeds 42 and 1337) → `pl_arbitrate.py --track injv --pivot <seed 42>`, which scores the agreement of the two transcripts as one minus their word error rate → `filter_tier.py` (agreement ≥ 0.8, at most 200 tokens, and at most 3 words per second of audio plus two). A re-run today keeps a few rows fewer than our 981, as the header of `filter_tier.py` explains, so the segment list is the exact record. To rebuild it without those two models, cut the segments listed in `pipelines/data_prep/tier80c_segments.tsv` (segment file, video id, segment index, start, end) and take the labels from the full copy `youtube_ccby_harvest_tier80c` that we uploaded to MDC (status in `mdc_listings/LISTINGS_INDEX.md`).
7. *Podcasts, Betawi, indo27 and the TTS pack* were assembled during an earlier mixing experiment, from clips that pass the trainer's filters, are not duplicates and are not among our evaluation probe clips (the Semarang and Bojonegoro probes). podfull is the whole podcast pool; betawi is the train split; indo27 is every validated 27.0 clip whose file name is not in `cv_id`; the TTS pack sorts each corpus's clips by audio checksum, shuffles them with `random.Random(20260924)` and keeps the first 700. `pipelines/stage1_curriculum/STAGE1_C2_MANIFESTS.json` records each of them by row count, hours and manifest checksum.
8. *Errington.* The typed transcripts were not time-aligned. `errington_repair/` aligns them with the MMS forced aligner and keeps the segments whose typed text agrees with at least one of two recognisers: our submission-3006 model, run locally, and the hosted speech model described in the disclosure, which received only Errington's audio and whose text is never a target (`run_alignment.sh` gives the stage order; the disclosure explains the tiers). Its first run gave 1,594 agreed segments (5.64 h), which are listed in `mdc_listings/errington_jje1_javanese.tar.gz`. The training set, "Errington v3", is the third version of this segment list: an intermediate refresh (v2) held 1,781 rows, and the final refresh, completed on our training machines on 30 September (UTC) with the same rules and a further batch of agreement checks, kept those and added 173, for 1,954 rows and 6.90 h. The v3 segments, each with its audio, its text and its position in the PARADISEC file, are the `breadth_insert` set of the Errington package we submitted to MDC on 13 November 2026 (`mdc_listings/LISTINGS_INDEX.md`); the refresh script is on those machines, and we can supply it. The 213-row stage-1 subset comes from an earlier pass: a forced alignment on 17 September and a higher-confidence selection on 22 September.
9. *Lumajang-ASR.* Uses the post-edited transcription column. Recordings longer than 30 s are cut at their largest pauses with the MMS forced aligner (`pipelines/data_prep/tools/fa_cut.py`) and a cut clip is kept when its alignment score is above −0.874, the 95th percentile of the scores the same aligner gives to mismatched audio–text pairs (`--pct 95`); filters: 1–30 s, 0.3–4.5 words/s, ≤ 800 characters, ≤ 440 tokens. 1,320 recordings (585 of them long) become 1,849 clips. The preparation runs on the CPU and took 1,593 s on our machine (`READY_lumajang_asr.json`). The MDC archive keeps the recordings in `Speaker_1/` … `Speaker_5/`, while `--audio-dir` is one folder, so gather them first, for example `mkdir -p lumajang_flat && find "<unpacked archive>" -name '*.opus' -exec ln -s {} lumajang_flat/ \;`, and pass `--tsv "<unpacked archive>/Mapping.tsv" --audio-dir lumajang_flat`. Six recordings of the corpus cannot be read by libsndfile; the script decodes them with ffmpeg (on the `PATH`), as our run did.

**Row lists.** This package records each manifest by row count, hours and checksum: `STAGE1_C2_MANIFESTS.json` for the stage-1 sources, `pipelines/arm_E/receipts/<seed>/STAGE_MANIFESTS.aggregate.json` for each seed's stage-1b manifest (rows and sha256), and for Lumajang-ASR `manifest_norm.tsv` with 1,849 rows, 9.89 h and sha256 `95285c4d…`. The Errington v3 manifest has 1,954 rows and 6.90 h (sha256 `4171782b…` in our run log). The manifests themselves hold their datasets' transcripts and stay with the data: the source manifests on our main machine, the Errington v3 list and the per-seed stage-1b manifests on our training machines. We are glad to share row lists with the organizers. The Opus copies are derived from the manifests by the script named in their row.

**Rebuilding the inputs on another machine.** Added during the organizers' verification:

- *`jember_clean.tsv`.* Decode the Jember clips with any Whisper checkpoint (the early fine-tune we used is not part of this package, so the list of set-aside rows can differ slightly): `python scripts/pseudo_label_local.py --model <checkpoint> --audio-dir <jember out>/clips --language javanese --out <jember out>/preds.tsv`, then `mkdir -p work/label_audit && python scripts/label_audit.py --set jember:<jember out>/manifest.tsv:<jember out>/preds.tsv --clean-dir work/label_audit --out-csv work/label_audit/label_audit.csv`, and use `work/label_audit/jember_clean.tsv`.
- *Absolute clip paths.* The trainer resolves relative clip paths against the one `--clips-root` in `$CH`, the Jember clip folder, and `build_stage_manifests.py` checks every replay clip at the path as given. Every manifest other than the Jember ones must therefore hold absolute paths in a `clip` column. For the replay pool of step 2, also give the Jember copies absolute paths: `awk -F'\t' -v OFS='\t' -v R=<jember out>/clips 'NR>1{$1=R"/"$1}1' jember_clean.tsv > jember_clean_abs.tsv`.
- *Datasets from our MDC copies* (OpenSLR 41, Suroboyoan, tier80c, Errington; `mdc_listings/LISTINGS_INDEX.md`). Their manifests name the audio in a relative `file` column; rewrite them as `clip<TAB>text` with absolute paths, picking the columns by name: `python -c "import csv,os,sys; r=csv.DictReader(open(sys.argv[1],encoding='utf-8'),delimiter='\t'); t=next(c for c in ('text','transcript') if c in r.fieldnames); print('clip\ttext'); [print(os.path.join(sys.argv[2],x['file'])+'\t'+x[t]) for x in r if len(sys.argv)<4 or x.get('stage')==sys.argv[3]]" manifest.tsv <unpacked package> > manifest_abs.tsv`. For Errington, run it on `transcripts.tsv` once with the extra argument `breadth` (213 rows: the stage-1 subset) and once with `breadth_insert` (1,954 rows: the `--errington` input of step 2). The Errington package is still under MDC review.
- *Names for step 2.* Copy the 36 stage-1 manifests into one folder as `B_stage1_<nn>_<source>.tsv` (`<nn>` = 01 … 36 in the order of `STAGE1_C2_MANIFESTS.json`) and the 16 focus manifests, in the order of step 3, as `B_focus_<nn>_<source>.tsv` (00 … 15). If your Lumajang-ASR preparation gives a few rows more or fewer than our 1,849, pass the count with `--expect-lumajang`.

**Not part of id-3228:** OpenSLR 35, YODAS, BabelSpeech, synthetic speech or text, the Purworejo, Klaten and Jepara MDC sets, and any pseudo-labelled audio other than tier80c and the 121 Errington rows labelled by our own recogniser.

## 4. Training, step by step

Run steps 1 to 3 once per seed (23, 96, 1337), one GPU each; steps 4 and 5 run once, on the three results.

**Base model.** `huggingface-cli download openai/whisper-large-v3 --revision 06f233fe06e710322aca913c1bc4249a0d71fce1 --local-dir base_v3`, then compare the files with `pipelines/stage1_curriculum/base_model_pins.json`.

**Flags shared by every stage** (`$CH` below):

```bash
CH="--clips-root <jember clips dir> --language javanese --fold-diacritics --epochs 1 --lr 1e-5 \
    --batch-size 8 --grad-accum 4 --num-workers 8 --label-smoothing 0.1 \
    --save-total-limit 1 --eval-steps 1000000 --seed $SEED"
```

The trainer runs in bf16 with 200 warm-up updates, drops clips over 30 s, transcripts over 800 characters and labels over 440 tokens, and saves the final model in FP32. (Stage 1 ran with the default `--eval-steps 250`; that setting only affects how often checkpoints are written.)

**Step 1 — breadth.** 36 manifests: the 16 focus manifests (the `MIX` line of `pipelines/focus/run_jpsbhv.sh`), plus podfull, betawi, indo27, the tts pack and the Errington stage-1 subset, plus an Opus copy of every manifest that is not already voice-note audio (Jember and the development set are not copied). That is 176,341 rows, 176,126 after the trainer's filters, 5,504 updates, about 2.7 h on an H100.

```bash
python training/finetune_whisper.py --manifest <36 manifests> --model-id base_v3 $CH --output-dir stage1_s$SEED
```

`STAGE1_C2_MANIFESTS.json` lists the 36 manifests with their rows, hours and source checksums: the 21 originals in training order, then the 15 Opus copies in source order. The position of each copy in our trainer call is in the stage-1 run records on our training machines, which we can supply; the order only affects how the seeded shuffle falls. The 24 kbps codec setting was chosen by matching the spectral roll-off of the development clips (`pipelines/stage1_curriculum/DATA_AUDIT.md`).

**Step 2 — breadth insert.** Build the stage-1b manifest, then train on it:

```bash
python pipelines/arm_E/build_stage_manifests.py $SEED manifests/ \
    --stage1-dir <dir with the stage-1 manifests as B_stage1_*.tsv and the focus manifests as B_focus_*.tsv> \
    --errington errington_v3_rows.tsv --lumajang lumajang_asr/manifest_norm.tsv
python training/finetune_whisper.py --manifest manifests/stage1b.tsv $CH --warmup-steps 20 \
    --model-id stage1_s$SEED/final --output-dir stage1b_s$SEED
```

`stage1b.tsv` holds 1,954 Errington rows, 1,849 Lumajang-ASR rows and 3,803 replay rows (7,606 in all). The builder looks in `--stage1-dir` for the 36 stage-1 manifests named `B_stage1_*.tsv` and the 16 focus manifests named `B_focus_00_*.tsv` … `B_focus_15_*.tsv`. It concatenates the stage-1 files in sorted file-name order and draws the replay rows with `random.Random(SEED).sample`, so the file names and the pool decide the sample. Our files were named `B_stage1_<nn>_<source>.tsv`, where `<source>` is the label that the receipt lists under `replay_by_source`; other names give an equally valid, different draw, and we can supply ours. Our pool had 173,541 rows: we had taken the 700 Jombang and 700 Multidialect TTS rows, and their 1,400 Opus copies, out of the stage-1 files beforehand (see their rows in the disclosure), and the builder samples whatever the files hold. The epoch is 238 updates, about 8 minutes. On all three of our machines the final save then ran out of RAM-disk space, so each stage-1b model was assembled from the checkpoint written at update 238, which holds the same weights (`pipelines/arm_E/salvage_stage1b.py`). Records: `pipelines/arm_E/receipts/<seed>/stage1b.receipt.aggregate.json`.

**Step 3 — focus epoch.** Train one epoch on the 16 focus manifests, in this order:

```bash
python training/finetune_whisper.py --manifest \
    jember_clean.tsv jember_clean.tsv jember_clean.tsv \
    fleurs_jv_train.tsv fleurs_id_train.tsv librivox_train.tsv mdc_lumajang/manifest.tsv \
    dev_train/manifest.tsv dev_train/manifest.tsv dev_train/manifest.tsv \
    mdc_semarang/manifest_noprobe.tsv slr41_manifest.tsv cv_id/manifest.tsv cv_jv_spont/manifest.tsv \
    suroboyoan_manifest.tsv <tier80c manifest> \
    $CH --model-id stage1b_s$SEED/final --output-dir stage2_s$SEED
```

This is the `MIX` line of `pipelines/focus/run_jpsbhv.sh`, the focus recipe of our earlier submissions, started from the stage-1b model: Jember ×3, FLEURS jv, FLEURS id, LibriVox, Lumajang TTS, dev ×3, Semarang, SLR41, CV-id, CV-jv-spont, Suroboyoan and tier80c. The epoch has 75,475 rows (75,312 after the trainer's filters) and 2,354 updates, and took 4,175 s, 4,174 s and 4,210 s for seeds 23, 96 and 1337. On our machines `pipelines/arm_E/run_E.sh` ran stage 1b and `pipelines/arm_E/run_E_stage2.sh` ran this epoch from the assembled stage-1b model. The per-seed records are in `pipelines/arm_E/receipts/<seed>/stage2.receipt.aggregate.json` (checksums of each seed's final weights, run time and loss).

**Step 4 — soup.**

```bash
python scripts/weight_soup.py --model stage2_s23/final --model stage2_s96/final --model stage2_s1337/final \
    --out soup_E --processor-from stage2_s23/final
```

A uniform FP32 mean, saved in FP16. `pipelines/arm_E/soup_E.sh` then checks that the file holds 1,259 finite tensors and that the output projection is either stored equal to the decoder embedding or left to be tied on load. Our soup's `model.safetensors` has sha256 `bc71a5570aeeff6bae7c1748ea4e047d697b2c17712c7be518995ed824fcfb0c` (`pipelines/arm_E/receipts/SOUP.receipt.aggregate.json`).

**Step 5 — package.**

```bash
scripts/package_and_gate.sh submission_src soup_E <model_ind dir> IN-JV_E.zip injv
```

Run it from the package root. `<model_ind dir>` is `model_ind/` from the submitted zip: the unmodified `openai/whisper-large-v3-turbo` weights, a secondary Indonesian branch that is selected only for clips tagged `ind`. The script copies the two inference files and both model folders, zips them, and runs a 12-clip smoke test. It needs `zip`/`unzip` and `LIT_DEV_DIR` pointing at the development set; `PAR=<python of an environment mirroring the official runtime>` is optional: the smoke test then runs with that interpreter after checking five package versions (tensorflow 2.21, keras 3, transformers 4.57.6, torch 2.11.0, qwen-asr 0.0.6). With an environment built from `requirements-min.txt`, leave `PAR` unset.

The archive we submitted is `IN-JV_2026-09-30_E_submission.zip`: 4,340,114,777 bytes, sha256 `0bae1d240dbc7364e97a03f6c56aa91f400c5b44a2a53b8c8cf9efb487dc9fe7` (`pipelines/arm_E/receipts/PACKAGE.aggregate.json`). Apart from `model/model.safetensors`, it is the same payload we had been submitting since id-2449.

## 5. Records of our run

Each step wrote a small JSON record when it finished. They are in `pipelines/arm_E/receipts/`, and they hold counts, checksums and timings; their path fields use the short folder names of the runners.

| Record | What it shows |
|---|---|
| `<seed>/STAGE_MANIFESTS.aggregate.json` | Stage-1b manifest: 1,954 Errington rows, 1,849 Lumajang-ASR rows and 3,803 replay rows by source, with the manifest's sha256; the focus list (16 manifests, 75,475 rows) |
| `<seed>/stage1b.receipt.aggregate.json` | Checksums of the stage-1b model, assembled from the checkpoint at update 238 |
| `<seed>/stage2.receipt.aggregate.json` | Checksums, run time and loss of the focus epoch; all three seeds finished on 29 September 2026 at 22:04 HST (30 September, 08:04 UTC) |
| `SOUP.receipt.aggregate.json`, `SOUP_VERIFY.aggregate.json` | The three-seed average: its sha256 (`bc71a557…`), its members, and the checks it passed (1,259 finite FP16 tensors; output projection equal to the decoder embedding, or left to be tied on load) |
| `VERDICT_E.aggregate.json` | The local-panel decision, with the rule written down beforehand: every check passed |
| `PACKAGE.aggregate.json` | The submitted archive, recorded under its build name `submission.zip`: 4,340,114,777 bytes, sha256 `0bae1d24…` |
| `GATES.aggregate.json` | Replays of that archive in the official container: paired development-panel replays against the 2449 payload, and the 2,118-row run-time rehearsal (1,393 s on an H100). Its `_E3` tags mean the candidate archive, as the header of `gate_E.sh` explains |

Times in these records are Hawaii time (HST, UTC−10) unless marked UTC. The submitted archive holds 24 files.

## 6. Inference

The submitted archive contains everything inference needs: `main.py`, `asr_engine.py`, `model/` and `model_ind/`. `weights_share/` holds the notices that go with the weights: `model/` is our MPL-2.0 fine-tune and carries the Apache-2.0 notice of its base, whisper-large-v3; `model_ind/` holds the unmodified whisper-large-v3-turbo weights under MIT.

**In the official container.** Our local replays ran the organizers' image (`lostintranscriptionprodacr.azurecr.io/lost-in-transcription-competition`, digest `sha256:7a311286889722f5867c4c44b76b4d5a2416b0a4303210d4f01d9aae0440ae3e`, built 9 September 2026) with `--network none --gpus 1 --cpus 4 --memory 64g`, the data mounted read-only at `/code_execution/data`, the zip at `/code_execution/submission/submission.zip`, and `bash /entrypoint.sh` as the command. The `just run` recipe of `drivendataorg/lost-in-transcription-runtime` starts the image tagged `:latest`; pull by the digest above to get the build we used, and add `--gpus all` to its `docker run` line, because without a GPU the engine falls back to the CPU.

**Locally.**

```bash
unzip IN-JV_2026-09-30_E_submission.zip -d src
# expects /data/test_metadata.csv (audio_filename, file_duration_seconds, language)
# or /data/submission_format.csv, and the audio in /data/clips/
LIT_DATA_DIR=/data LIT_SUBMISSION_PATH=out.csv python src/main.py
```

`main.py` takes the clip list from `submission_format.csv` (or `test_metadata.csv`) and each clip's language tag from `test_metadata.csv`, loads `model/` and `model_ind/`, transcribes with the Hugging Face Whisper pipeline (30 s chunks, batch 16, beam 5, `language=javanese` for clips tagged `javind` or `jav`) and writes the pipeline's text as it is to the submission file; the scorer does the normalising. The scored `main.py` also printed a short summary of the metadata file at the start of each run; that function was removed from this release at the organizers' request (the disclosure document, "Test-set summary in the run log", describes what it printed). Two things to check:

- The log should show `ENGINE=DualWhisperEngine cs=.../src/model`. If `model/` is missing, `main.py` falls back to the hub id `openai/whisper-large-v3`: without network access, as in the official container, that stops the run, and with network access it runs the untuned base model, which scores much worse.
- Apart from the two path variables in the command above, leave the `LIT_*` environment variables unset. The others change decoding (beam, batch, routing, guards, engine); `submission_src/README.md` lists them, and id-3228 ran with none of them set.

## 7. Good to know when reproducing

- **Run-to-run variation.** Training is not bit-reproducible: the same seed on the same machine gives slightly different weights, because GPU kernels and the data loader's reduction order are nondeterministic. As a guide, three same-seed runs of one of our earlier models differed by 0.0006–0.0021 WER across our local probes, and four closely related single-seed submissions (variants of one recipe) spread over about 0.003 on the public leaderboard. We expect the three-seed average to narrow the spread; we did not measure that.
- **Disk.** Keep about 24 GiB free where a stage writes its output (see §2). If the final save runs out of space, the last checkpoint holds the same weights; `pipelines/arm_E/salvage_stage1b.py` shows how we assembled a final model from it, as we did for stage 1b.
- **Temporary directory.** Use a short `TMPDIR`: under deep paths the trainer's worker sockets exceed the 108-character limit for Unix socket paths.
- **Decoder prefix.** Our collator compares the first label token with `bos_token_id` (50257) rather than the decoder-start token (50258) (`training/finetune_whisper.py`, line 190), so the start-of-transcript token stays in the labels. Every model here was trained this way; keep it to match our weights.
- **Local validation.** For this model family our local panels did not predict the public or private ordering: they rated id-3228 slightly below its predecessor 3006, which it then beat on both splits. Every final-week selection rule was written down before its results existed, and id-3228 passed each of its checks (`pipelines/arm_E/receipts/VERDICT_E.aggregate.json`); question 9 of the write-up has the figures.
