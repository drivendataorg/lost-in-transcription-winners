# Solution - Lost in Transcription: Spanish–Nahuatl track

Username: siddhantchaudhary036 (solo)

Final submission: S11, platform id-3512. WER 0.3272 public / **0.3161 private**.

## Summary

The system is an 11-model speech recognition ensemble for code-switched Spanish–Nahuatl voice
notes in three Nahuatl varieties: Highland Puebla `azz`, Western Sierra Puebla `nhi` and Western
Huasteca `nhw`.

**What kind of data preprocessing did you do?**
- **Spelling.** Every training transcript is re-spelled into the scoring orthography (k/s/u/j,
  ts; Spanish words kept in Spanish spelling) by rule-based mappers in
  `src/data/pipeline_lib.py`. This matters because the metric is exact-spelling: writing /k/ as
  `qu` instead of `k` alone costs 33.5 % WER on the references.
- **Sources.** Training audio comes from the competition dev set and Tetelancingo, plus the
  Zacatlán-Tepetzintla and Tequila-Zongolica ASR sets (MDC), OpenSLR 92 Highland Puebla, and
  Western Huasteca.
- **Western Huasteca alignment.** For Western Huasteca I built 17.5 h of clips by aligning the
  owner's long-form transcripts to the original field recordings
  (`src/data/build_huasteca_asr.py`). nhw has no training data on MDC outside the dev set.
- **Recipes.** Hashed, reproducible data mixes oversample the scarce varieties so the training
  mix matches the test variety mix.
- **Test audio** gets no preprocessing beyond decoding to 16 kHz mono inside `asr.py`.

**What models and pretrained backbones did you use? Is the final prediction an ensemble?**

Yes, an ensemble of 11 models.

Seven CTC acoustic models, all fine-tuned end to end:
- omniASR CTC v2 (Meta Omnilingual ASR): one 3B, three 1B and two 300M;
- w2v-BERT 2.0 with a CTC head.

Each CTC model is decoded with pyctcdecode and an order-4 word KenLM (beam 64). The KenLM
text is the training transcripts, the full OpenSLR 92 and Zongolica transcripts, and the
Daily Expressions corpus.

Four Whisper LoRA models (large-v3 ×3, large-v2 ×1, converted to CTranslate2 for
faster-whisper) act as extra text voters. The hypotheses are combined by word-level ROVER
around the 3B pivot, then minimum-Bayes-risk selection over [11 hypotheses + the ROVER output].

**Did you modify the output of your trained models?** Yes:
- **Variety from text.** The platform's `language` column holds only the track code, so the
  variety is inferred from the first-pass text with per-variety KenLMs. azz and nhi clips are
  then re-decoded with their own LM.
- **Long clips** (> 30 s) are split at the quietest 200 ms.
- Acute accents are stripped from Nahuatl words in nhi output.
- A placeholder word is written for any empty transcript.

Every choice was made on a fixed 142-clip held-out dev slice, using a variety-reweighted WER and
paired bootstrap tests. Held-out estimate of this configuration: 0.2952.

# Setup

Inference needs:
- Linux x86_64 and an NVIDIA GPU with a CUDA 13 driver. It was developed and scored on one
  A100 80GB.
- About 45 GB of free disk: 20.8 GB of weights, plus a 20.8 GB zip if you use Docker.

There are two ways to run it. Option A is the official competition runtime, the exact
environment that produced the score. Option B is a plain Python environment.

1. **Install the prerequisites**
   - Python 3.12 (the runtime ran 3.12.14). Option A needs it only to download the weights.
   - Option A: [Docker](https://docs.docker.com/get-docker/), the
     [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/index.html),
     [just](https://github.com/casey/just) ≥ 1.40 and about 12 GB for the image. Then:
     ```bash
     git clone https://github.com/drivendataorg/lost-in-transcription-runtime.git
     cd lost-in-transcription-runtime && just pull && cd ..
     ```
   - Option B: system packages for building KenLM and decoding audio:
     ```bash
     sudo apt-get install -y build-essential cmake libboost-all-dev libeigen3-dev zlib1g-dev ffmpeg libsndfile1
     ```

2. **Install the required Python packages**
   - Option A: only `pip install "huggingface_hub==0.36.2"`.
   - Option B: install `requirements.txt`. It has the runtime's pins, plus the CUDA 12
     cuBLAS/cuDNN that CTranslate2 loads. Option A is the reference: if anything differs, use A.
     ```bash
     python3.12 -m venv .venv && source .venv/bin/activate
     pip install "numpy==2.3.5" "cython>=3.0.0" setuptools wheel
     pip install --no-build-isolation kenlm==0.3.0      # builds against the installed numpy
     pip install -r requirements.txt
     export LD_LIBRARY_PATH="$(python -c 'import nvidia.cublas, nvidia.cudnn, os; print(os.path.dirname(nvidia.cublas.__file__)+"/lib:"+os.path.dirname(nvidia.cudnn.__file__)+"/lib")'):$LD_LIBRARY_PATH"
     ```

3. **Trained weights** (20.8 GB). They are the `assets/` folder of the scored zip:
   7 fp16 safetensors CTC models, 4 CTranslate2 int8_float16 Whisper models, 4 KenLM ARPA files
   and `ensemble.json`. They are not included in this repository. To get them, retrain the
   models with the steps in "Run training".

4. **Data.** You do not need any data beyond the competition's own: a folder with `clips/` and
   `test_metadata.csv` (columns `audio_filename,language`). The dev set download works as-is,
   because `main.py` also accepts its `metadata.tsv`. For any other audio, run
   `python scripts/make_manifest.py --audio-dir <folder> --data-dir <out>`.

The structure of the directory before running inference or training should be:

```
.
├── README.md                 <- this file
├── TRAINING.md               <- exact, ordered commands from raw data to the bundle
├── LICENSE                   <- MPL-2.0
├── requirements.txt          <- inference without Docker (runtime pins)
├── requirements-train.txt    <- local client for the training pipeline (Modal)
├── checksums/
│   └── S11_SHA256SUMS.txt    <- SHA-256 of all 53 entries of the scored zip
├── submission/               <- the scored S11 bundle; zips 1:1 into submission.zip
│   ├── main.py               <- platform entrypoint, byte-identical to what was scored
│   ├── asr.py                <- inference backend, byte-identical to what was scored
│   └── assets/               <- trained models (this archive's equivalent of the template's models/)
│       ├── ensemble.json     <- exact S11 ensemble configuration (shipped)
│       ├── kenlm/{all,azz,nhi,nhw}_o4.arpa                      (downloaded, step 3)
│       ├── m_{3b,1b51,1bdc,1b7c,wb,p3a,p3m}/  CTC models          (downloaded)
│       └── t_{wlv3,wc,w1,wb}/                 Whisper CTranslate2 (downloaded)
├── scripts/
│   ├── download_weights.py   <- fetch assets/ from Hugging Face, then verify
│   ├── verify_assets.py      <- check submission/ against checksums/S11_SHA256SUMS.txt
│   ├── run_inference.py      <- run the bundle without Docker
│   ├── make_manifest.py      <- turn any audio folder into the platform data layout
│   ├── score.py              <- competition WER (+ per-variety, reweighted)
│   └── modal_run.sh          <- `modal run` wrapper used by TRAINING.md
├── configs/
│   ├── members/              <- frozen config.json / summary.json of all 11 training runs
│   ├── recipes/              <- frozen recipe.json of the 7 training recipes (split.json files not included)
│   └── kenlm/lm_report.json  <- sentence/word counts of the 4 KenLMs
└── src/                      <- training pipeline (Modal apps + local scripts)
    ├── data/                 <- ingest, clip builders, orthography mappers, recipe builder
    ├── train/                <- omniASR CTC, w2v-BERT, Whisper LoRA trainers; exports
    ├── lm/                   <- KenLM build (decode_ctc_lm.py::build_lms)
    ├── eval/                 <- held-out real-path evaluation, end-to-end rehearsal, bootstrap
    └── tooling/              <- asset staging, fp16 re-save, hashing/repair, zip builder
```

The weights live in `submission/assets/` instead of a top-level `models/` folder, because
`asr.py` loads them from there and the folder zips 1:1 into the submission.

# Hardware

The solution was run on the competition runtime for inference (1× NVIDIA A100 80GB PCIe, 24
vCPU, 220 GB RAM, Linux, CUDA 13.0, Python 3.12) and on Modal cloud GPUs for training.

Training time: ≈ 13.1 GPU-hours for the 9 of 11 runs with recorded wall-clock, plus an estimated
1.5–2 h for the other two.

Inference time: 3,951 s for the 1,235 test clips.

| | Inference | Training |
|---|---|---|
| Machine | Competition runtime: 1× NVIDIA A100 80GB PCIe, 24 vCPU, 220 GB RAM | Modal cloud containers (Linux): H200 141GB for the 3B model, H100 80GB for the 1B/300M/w2v-BERT models, A100 80GB for the Whisper LoRAs; 16 vCPU / 128 GB RAM per CTC job; CPU-only containers for data, recipes and LMs. Orchestrated from a Windows laptop with no local GPU. |
| Time | 3,951 s for 1,235 clips (models ready after 30.5 s; ~3.2 s per clip) | 3B 166 min; 1B 145 / 92 / 146 min; w2v-BERT 87 min; 300M 24 / 21 min; Whisper 51 / 52 min. Not recorded: wlv3 and the 3-epoch Whisper wb. Data ingest ~1 h; recipes, exports and LMs a few minutes each. |

GPU memory was not profiled. All 11 models (~20 GB of weights) are loaded at once, plus the
pyctcdecode decoders with their ARPA LMs, and this fit on the 80 GB A100.

# Run training

Training is a sequence of Modal jobs: GPU training runs that launch in the background and take
1–3 h each. Because of that it is documented as ordered commands rather than one script.
`TRAINING.md` lists every command with the exact flags of each shipped run, expected outputs and
wall-clock times:

1. raw-data ingest;
2. 7 training recipes;
3. 11 training runs;
4. exports (omniASR → Hugging Face Wav2Vec2ForCTC fp16; Whisper LoRA → CTranslate2);
5. 4 KenLM models;
6. assembling, verifying and zipping the bundle.

`scripts/modal_run.sh` is the entry point for each step.

**Training requires Modal.** Every training step is a Modal app, run with `modal run` through
`scripts/modal_run.sh`. The steps read and write the Modal volumes `nahuatl-data` and
`nahuatl-ckpts`, and take the MDC API key from a Modal secret. There is no local path: you need a
Modal account with GPU access, or you must adapt the code to run without Modal. Inference does not
need Modal.

- **Data sources and where each is used:**

  | Source | Needed for | Where |
  |---|---|---|
  | Competition dev set, Tetelancingo | all models | MDC (competition data) |
  | Zacatlán-Tepetzintla ASR, Tequila-Zongolica ASR, Daily Expressions | most models / LM | MDC |
  | OpenSLR 92 Highland Puebla Nahuatl | 5 CTC models, LM | openslr.org/92 |
  | Western Huasteca transcripts | 9 of 11 models | MDC |
  | Western Huasteca audio | 9 of 11 models | corpus owner's distribution zip (URL in `src/data/ingest_huasteca.py`) |
  | Revised Zacatlán transcripts (2026-08-14) | 9 of 11 models | from the corpus owner |

- **Weights size:** the final bundle is 20.8 GB: 6.2 GB for the 3B model, 2.0 GB for each 1B,
  1.2 GB for w2v-BERT, 0.65 GB for each 300M, 1.55 GB for each Whisper model and 52 MB of LMs.
- **Where weights are saved by default:** on the Modal volume `nahuatl-ckpts`. That means
  `omniasr_runs/<run>/avg.pt`, `hf_exports/<run>@avg/`, `runs/<run>/best/` and
  `runs/<run>/submission_assets/faster_whisper/`, `kenlm_r2/<lm>/` and finally
  `submission_assets/<tag>/`. TRAINING.md §6 downloads them into `submission/assets/`.
- **How to access the trained weights without retraining:** Setup step 3.
- **Network access:** training needs it, both for the data and for the base models (omniASR
  cards through fairseq2; `facebook/w2v-bert-2.0` and `openai/whisper-large-v{2,3}` from
  Hugging Face, cached on the volume). Inference needs no network.
- **Determinism:** seeds are fixed, but GPU training is not bit-deterministic, so retrained
  weights will differ slightly from the released ones.

# Run inference

The entry point is the unmodified `submission/main.py`. It reads `test_metadata.csv` and the
clips, transcribes every clip independently with `asr.py`, and writes `submission.csv`. No
retraining, preprocessing step or manual input is involved. It works on any new audio in the
same format as the test data.

**A. Official runtime (Docker)**

```bash
python src/tooling/build_zip.py --target s11_real          # -> S11_REAL_omniasr-w2vbert-whisper4-mbr11.zip, validated
cp S11_REAL_omniasr-w2vbert-whisper4-mbr11.zip lost-in-transcription-runtime/submission/submission.zip
# put the test data in lost-in-transcription-runtime/data/data/{clips/, test_metadata.csv}
cd lost-in-transcription-runtime && just run
# -> submission/submission.csv (audio_filename,transcript) and submission/log.txt
```

`build_zip.py` stores the weights uncompressed and checks that `main.py` is at the zip root
and that every member, voter and LM named in `ensemble.json` is present. The rebuilt zip has
the same 53 entries as the scored one.

**B. Without Docker**

```bash
python scripts/run_inference.py --data-dir <folder with clips/ and test_metadata.csv> --out-dir outputs
python scripts/score.py --pred outputs/submission.csv --ref <dev folder>/metadata.tsv   # optional, needs references
```

```
$ python scripts/run_inference.py --help
usage: run_inference.py [-h] --data-dir DATA_DIR [--out-dir OUT_DIR] [--no-time-limits]

options:
  --data-dir DATA_DIR  folder with clips/ and test_metadata.csv
  --out-dir OUT_DIR    where submission.csv is written [default: outputs/]
  --no-time-limits     lift the 6,600 s budget and the 4,500 s optional-voter cutoff
```

The default is exactly the platform behaviour. For new data that is larger than the test set,
or a GPU slower than the A100, add `--no-time-limits` (see the pitfalls below).

- **Data sources:** only the input folder (`clips/` + `test_metadata.csv`) and
  `submission/assets/`.
- **Preprocessing:** none as a separate step. Audio is decoded to 16 kHz mono in memory, and any
  length or format that ffmpeg/libsndfile reads works.
- **Interim files:** none.
- **Files written:** only `submission.csv` (`audio_filename,transcript`, one row per manifest
  entry) in `--out-dir`, or in `submission/` under Docker together with `log.txt`.
- **Sanity check on the dev set:** a variety-reweighted WER of about 0.03. This is not a
  quality estimate: five of the CTC models were trained on all dev clips, so it only shows the
  models loaded and decode correctly. The held-out estimate is 0.2952. On the test set,
  DrivenData scored 0.3272 public / 0.3161 private.

**Common pitfalls**
- **Time guards.** `main.py` stops transcribing after 6,600 s and writes a placeholder for any
  remaining clip, so the CSV always exists. The three optional Whisper voters (wc, w1, wb) are
  skipped once transcription has run for 4,500 s. Neither fired on the test set (3,951 s total).
  On slower GPUs or bigger inputs, `scripts/run_inference.py --no-time-limits` lifts both
  without editing the bundle.
- **Harmless log noise.** pyctcdecode prints "Found entries of length > 1 in alphabet" (the
  placeholder labels for pad/eos/unk are never emitted). It also prints "Unigrams and labels
  don't seem to agree" for the w2v-BERT member, whose 63-symbol alphabet lacks a few rare LM
  characters. KenLM prints "Loading the LM will be faster if you build a binary file". All of
  these appeared in the scored run.
- **Verify downloads.** Multi-GB downloads can be corrupted silently: the file size stays right
  and the loader does not complain. This happened to us twice during the competition. Always
  check that `scripts/verify_assets.py` reports IDENTICAL.
- **Logging.** On real runs `main.py` logs only counts and timings, never filenames or
  transcripts, to respect the competition's no-test-information logging rule.
- **Process exit.** `main.py` ends with `os._exit` after flushing the CSV. That avoids a crash
  in KenLM's C++ destructor at interpreter shutdown, so the exit code is 0 even though
  teardown is skipped.

# License

Code: Mozilla Public License 2.0 (`LICENSE`).

Pre-trained base models:
- omniASR (Apache-2.0);
- w2v-BERT 2.0 (MIT);
- Whisper large-v2/v3 (Apache-2.0 on Hugging Face, MIT on GitHub).

Datasets: see the External Data and Models Disclosure form.
