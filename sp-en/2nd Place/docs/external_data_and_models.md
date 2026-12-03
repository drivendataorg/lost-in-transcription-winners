# External assets used by the final winning solution

Own solution source is MPL-2.0. Third-party assets retain the licenses below; the root license does not relicense model weights, data or libraries. See upstream notices for attribution and terms.

| Asset | Official source | License | Role |
|---|---|---|---|
| Official Spanish–English development set | https://mozilladatacollective.com/datasets/cmtj5u8dn006gnz08gjnknbji | Competition/data access terms | Training and diagnostic evaluation |
| Bangor Miami Spanish-English Corpus | https://mozilladatacollective.com/datasets/cmmfulo4r018bnz07py4q9t09 | GPL-3.0-or-later, copyleft, plus MDC usage condition | Five fine-tuned members; four conversations held out |
| Whisper large-v3 | https://huggingface.co/openai/whisper-large-v3 | Apache-2.0 | v2b, s1, dev10 bases |
| Whisper large-v3-turbo | https://huggingface.co/openai/whisper-large-v3-turbo | MIT | Turbo base |
| omniASR-CTC-1B-v2 | https://github.com/facebookresearch/omnilingual-asr | Apache-2.0 | Omni CTC base |
| Parakeet TDT0.6B v3, ONNX conversion | https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx | CC-BY-4.0 | Zero-shot; original by NVIDIA |
| Qwen3-ASR-1.7B | https://huggingface.co/Qwen/Qwen3-ASR-1.7B | Apache-2.0 | Zero-shot |
| Silero VAD, bundled with faster-whisper | https://github.com/snakers4/silero-vad | MIT | Whisper segmentation |
| onnx-asr0.12.0 | https://github.com/istupakov/onnx-asr | MIT | Vendored Parakeet inference |

Pinned base and conversion revisions are in `configs/whisper_base_revisions.json`, `configs/parakeet_revision.json` and `scripts/download_models.py`. Exact submitted model bytes are authoritative and recorded in `configs/original_3378_files.json`. The historical base download time/revision for every auxiliary is not fully recoverable; no current `latest` reference is asserted to identify the historical runtime.

The Miami MDC page adds a condition on training large language models unless all their training data is public. This solution fine-tunes Whisper and CTC speech-recognition models. The corpus itself is not redistributed here.

Final inference runs locally with the listed models and requires no hosted ASR API.

The original onnx-asr MIT notice is included verbatim in `docs/third-party/onnx-asr-MIT.txt` and inside the original bundle. Installed dependencies retain their upstream notices. The participant photo was provided for the requested announcement and is unchanged.
