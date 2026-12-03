# scripts/

Data preparation, weight averaging and packaging. Every script here takes its inputs as arguments and runs anywhere; each one opens with a header that gives its inputs, outputs and usage. The main README shows where each fits (§3 for data, §4 for training).

Most of these are the files that ran. Four restate, for one machine, a step that ran inside a larger job on ours: `build_injv_tier.sh`, `filter_tier.py`, `opus_channel_copy.py` and `make_dev_train_manifest.py`. `package_and_gate.sh` reads from the environment what were fixed paths, and `pl_arbitrate.py` holds the scoring and the vote that tier80c used. Each header says how the script relates to our run. Tags such as `D19` in comments and messages are our own change identifiers.

## Preparing the training manifests

| Script | What it does |
|---|---|
| `prepare_jember.py` | Cuts the Jember sessions into one 16 kHz clip per utterance and writes the first Jember manifest. |
| `label_audit.py` | Compares each label with a model's transcript of the same clip and writes the cleaned manifest (`jember_clean.tsv`), setting aside the rows that disagree most. |
| `make_dev_train_manifest.py` | Turns the development set's `metadata.tsv` into a training manifest. |
| `make_dev_ground_truth.py` | Writes `ground_truth.csv` from the development set, for scoring with the organizers' `score.py`. |
| `prepare_mdc.py` | Prepares one MDC dialect-TTS corpus: pairs audio with sentences, converts to 16 kHz WAV and writes a manifest. |
| `prepare_open_manifests.py` | Writes the FLEURS (Javanese and Indonesian) and LibriVox-Indonesia manifests. |
| `prepare_slr35.py` | Builds a manifest from an OpenSLR 35 tree. OpenSLR 35 is not part of id-3228; OpenSLR 41 follows the same manifest convention. |
| `opus_channel_copy.py` | Makes the stage-1 "voice-note channel" copy of a manifest: each clip goes through 24 kbps Opus and back to 16 kHz WAV. |
| `codec_augment.py` | An earlier, randomised codec augmenter. It is not used for id-3228. |

## The tier80c chain (CC-BY YouTube segments)

| Script | What it does |
|---|---|
| `yt_cc_harvest.py` | Step 1. Finds Creative Commons videos, records each video's licence and downloads the audio. |
| `segment_long_audio.py` | Step 2. Cuts long recordings into clips of about 3 to 30 s at pauses. |
| `pseudo_label_local.py` | Step 3. Transcribes the clips with a local Whisper checkpoint; run once per labelling model. |
| `pl_arbitrate.py` | Step 4. Scores how well two labellers' transcripts agree on each clip. |
| `filter_tier.py` | Step 5. Keeps the rows with agreement ≥ 0.8 that are within the token and speaking-rate limits. |
| `build_injv_tier.sh` | Runs steps 2 to 5 in order. |
| `segment_captions.py` | An alternative segmenter that cuts at caption timings. The tier80c chain does not call it. |

## Finishing a model

| Script | What it does |
|---|---|
| `weight_soup.py` | Averages the weights of the three seeds: the mean is taken in FP32 and saved once in FP16. |
| `package_and_gate.sh` | Builds a submission zip and smoke-tests it on a 12-clip fixture drawn from the development set. |
