# submission_src/

The inference code as it was scored, with one removal (below). These two files sit at the root of the submitted archive:

| File | sha256 |
|---|---|
| `main.py` | `bcce26409bf18fe7604ac5d6ff7ea0dc6c77bde1fa48df6f04a5381b12c4e13d` |
| `asr_engine.py` | `339bfb2fbcd0c8f4521471981c982276e6edf2ec930749d96224d420d42b3efc` |

`asr_engine.py` is an unmodified copy of the file in the submitted archive. `main.py` is too, except that the test-set summary that the scored `main.py` printed (`log_manifest_schema()`) was removed after the competition at the organizers' request; the scored archive still has it. This walkthrough describes the released files.

## `main.py` — the entry point

The official container unpacks the zip into `/code_execution/src` and runs `main.py`, which:

1. **Reads the clip list** (`read_manifest`): `submission_format.csv` if present, otherwise `test_metadata.csv`, and attaches each clip's `language` tag from `test_metadata.csv`.
2. **Finds the model** (`resolve_model`): the bundled `model/` folder. Without it, the script falls back to the hub id `openai/whisper-large-v3`, which only works with network access.
3. **Transcribes** (`load_engine`, `transcribe_manifest` in `asr_engine.py`).
4. **Writes** `submission/submission.csv` with the columns `audio_filename` and `transcript`. The text is written as the pipeline returns it; the scorer normalises.

Environment variables (all optional; the container sets none, and id-3228 ran with none of them set). The first two only say where the data and the output are; the others change how clips are decoded:

| Variable | Default | Purpose |
|---|---|---|
| `LIT_DATA_DIR` | `/code_execution/data` | where `test_metadata.csv` and `clips/` are |
| `LIT_SUBMISSION_PATH` | `/code_execution/submission/submission.csv` | output file |
| `LIT_MODEL` | (bundled `model/`) | use another model directory |
| `LIT_IND_MODEL` | (the `model_ind/` folder beside `model/`) | use another model for clips tagged `ind` |
| `LIT_BATCH_SIZE`, `LIT_NUM_BEAMS` | 16, 5 | batch size and beam width |
| `LIT_LANGUAGE_ROUTING` | `on` | `off` lets Whisper detect the language of every clip |
| `LIT_CS_LANGUAGE` | `javanese` | language given to Whisper for clips not tagged `ind` or `jav` |
| `LIT_NO_REPEAT_NGRAM`, `LIT_COMPRESSION_RATIO_THRESHOLD`, `LIT_LOGPROB_THRESHOLD` | unset | optional decoder guards; off in this submission (`SHIP_GUARDS = False`) |
| `LIT_MAX_WORDS_PER_SEC` | unset | optional cap that shortens a transcript after decoding; off in this submission |
| `LIT_ENGINE`, `LIT_ENSEMBLE`, `LIT_ENSEMBLE_CONFIG`, `LIT_TIME_BUDGET_S`, `LIT_QWEN_CHUNK`, `LIT_QWEN_CONTEXT`, `LIT_QWEN_LANGUAGE` | — | settings of the engines from earlier experiments (see `load_engine` below); they have no effect on this archive unless set |

## `asr_engine.py` — the engines

- **`WhisperEngine`** wraps the Hugging Face speech-recognition pipeline: FP16 on GPU, 30 s chunks for long clips, batch size 16, beam 5. `route()` turns a clip's language tag into a Whisper language name: `ind` → `indonesian`, `jav` → `javanese`, and anything else (including `javind`) → `javanese`.
- **`DualWhisperEngine`** holds two `WhisperEngine`s: the fine-tuned model in `model/` and the unmodified model in `model_ind/`. Clips tagged `ind` go to the second; everything else goes to the first. This is the engine our archive uses, because `model_ind/` sits beside `model/`; the log line `ENGINE=DualWhisperEngine cs=… ind=…` confirms it. Every test clip is tagged `javind`, so on the test set all clips go to `model/`.
- **`transcribe_manifest`** groups clips by routed language so they can be batched, and returns `{filename: transcript}`. Grouping only batches the computation; each clip is decoded on its own.
- **`load_engine`** picks the engine. The file also contains engines from earlier experiments (`QwenEngine`, `MBREnsembleEngine` and its MBR/ROVER helpers). They are chosen only when an `ensemble.json` or a Qwen model is present, or when `LIT_ENSEMBLE_CONFIG` or `LIT_ENGINE=qwen` is set; none of this applies to our archive as submitted.

Short tags in the comments such as `D19` are our own change identifiers; the comments around them explain each change.
