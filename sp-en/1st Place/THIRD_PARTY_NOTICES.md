# THIRD-PARTY NOTICES — Lost in Transcription: Spanish–English Track — 1st place solution (submission id-3329, "v15")
The original code of this solution is licensed under the **Mozilla Public License 2.0** (`LICENSE`).
The solution includes, modifies or depends on the third-party components listed below. Each component stays under its own licence.
Full licence texts are in `LICENSES/`: `Apache-2.0.txt`, `MIT-VibeVoice.txt`, `CC-BY-4.0.txt`, `GPL-3.0-or-later.txt` (data reference only).

## 1. Model weights shipped in the submission (`assets/` of `submission.zip`)
| Component | Upstream (Hugging Face, revision) | Licence | What we changed |
|---|---|---|---|
| Qwen3-ASR-1.7B | `Qwen/Qwen3-ASR-1.7B` @ `7278e1e70fe2` | Apache-2.0 | **Modified**: three successive full fine-tunings — r2 (Bangor Miami utterances ≥ 0.8 s) → r3 (+ 15–40 s Bangor windows) → r3ft (+ competition development set). Shipped as `assets/ckpt_r2` (= r3) and `assets/ckpt_r2ft_delta` (= r3ft stored as a delta to r3, rebuilt and sha256-checked at run time). |
| Qwen3-Omni-30B-A3B-Instruct | `Qwen/Qwen3-Omni-30B-A3B-Instruct` @ `26291f793822` | Apache-2.0 (model card `license_name: apache-2.0`; QwenLM/Qwen3-Omni LICENSE) | **Modified**: LoRA fine-tuning (Bangor Miami + DS-3), merged, FP8-dynamic quantisation with llm-compressor (`assets/omni_fp8`). |
| Whisper large-v3 | `openai/whisper-large-v3` @ `06f233fe06e7` | Apache-2.0 (weights); MIT (openai/whisper code) | **Modified**: LoRA fine-tuning (Bangor Miami + DS-3), merged, converted to CTranslate2 float16 (`assets/whisper_lv3`). |
| Parakeet-TDT-0.6B-v3 | `nvidia/parakeet-tdt-0.6b-v3` @ `541d1f99c6b0` | **CC-BY-4.0** | **Modified**: fine-tuning (Bangor Miami + DS-3), exported (`assets/parakeet_ft`). Attribution: *"Parakeet-TDT-0.6B-v3" by NVIDIA, licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/); fine-tuned by the author of this solution.* |
| Cohere Transcribe 03-2026 | `CohereLabs/cohere-transcribe-03-2026` @ `b1eacc2686a3` | Apache-2.0 | **Modified**: full fine-tuning (Bangor Miami + DS-3), converted to the official bf16 layout (`assets/cohere`, `assets/cohere/NOTICE`). Weights were downloaded from the byte-identical public mirror `evewashere/cohere-transcribe-03-2026-ungated` (sha256 of all 5 LFS files = official). |
| VibeVoice-ASR | `microsoft/VibeVoice-ASR` @ `d0c9efdb8d61` | MIT | **Unmodified** (all 8 shards byte-identical to the official sha256). Stored losslessly compressed (`pak16`) and restored at run time. |
| Qwen2.5-7B tokenizer | `Qwen/Qwen2.5-7B` @ `d14972939875` | Apache-2.0 | Unmodified tokenizer files used by VibeVoice-ASR (`assets/qwen25_tok`). |

## 2. Third-party source code included
| Component | Upstream | Licence | Notes |
|---|---|---|---|
| VibeVoice modelling/processing code | `microsoft/VibeVoice` @ `1541f590` — Copyright (c) 2025 Microsoft | MIT | **Modified subset** in `submission/vv_kode/`: ASR path only. The package `__init__` files are emptied because the originals import the TTS/streaming modules, and the `diffusers` scheduler import is replaced by a small stub. MIT notice: `submission/vv_kode/LICENSE_VibeVoice_MIT`. |
| `qwen3_asr_sft.py` (SFT script used for r2) | `QwenLM/Qwen3-ASR` — Copyright 2026 The Alibaba Qwen team | Apache-2.0 | `training/qwen_r2/qwen3_asr_sft.py`; upstream licence header kept. |

## 3. Software used for training and inference (installed, not redistributed)
Inference runs in the organisers' runtime image. Training environments were installed from PyPI/GitHub. Licences come from PyPI/GitHub metadata, checked 3 Oct 2026.

- torch: Apache-2.0 / BSD-style
- transformers, vLLM 0.23, peft, accelerate, datasets, huggingface-hub, safetensors: Apache-2.0
- llm-compressor: Apache-2.0
- NVIDIA NeMo: Apache-2.0
- qwen-asr, qwen-tts: Apache-2.0
- flash-attention: BSD-3-Clause
- CTranslate2, faster-whisper: MIT
- llama.cpp: MIT
- soundfile: BSD-3-Clause
- librosa: ISC
- numpy: BSD-3-Clause
- boto3: Apache-2.0
- FFmpeg: LGPL/GPL, invoked as an external binary

## 4. Models used only to build the synthetic training set DS-3 (not part of the submission)
| Component | Licence |
|---|---|
| `openai/gpt-oss-20b` (GGUF `ggml-org/gpt-oss-20b-GGUF`, MXFP4), served with llama.cpp | Apache-2.0 (llama.cpp MIT) |
| `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` @ `5ecdb67327fd`, `Qwen/Qwen3-TTS-12Hz-1.7B-Base` @ `fd4b25438912` | Apache-2.0 |
| kNN-VC (`bshall/knn-vc`, torch.hub, prematched HiFi-GAN) — Copyright (c) 2023 MediaLab, Department of Electrical & Electronic Engineering, Stellenbosch University | MIT |
| WavLM-Large (Microsoft, `microsoft/unilm`) | MIT |

## 5. Training data (NOT included in this repository)
- **Bangor Miami corpus** (BangorTalk, http://bangortalk.org.uk/). Also hosted on Mozilla Data Collective as a highlighted dataset of this competition (`cmmfulo4r018bnz07py4q9t09`). Licence: **GPL-3.0-or-later**. Please cite:
  Deuchar, M., Davies, P., Herring, J. R., Parafita Couto, M. C., & Carter, D. (2014). Building bilingual corpora. In E. M. Thomas & I. Mennen (Eds.), *Advances in the Study of Bilingualism* (pp. 93–110). Multilingual Matters.
  BangorTalk states that permission is not granted to train an AI large language model on its material unless all of that model's training data is made publicly available. Bangor Miami and the competition development set are public on Mozilla Data Collective; DS-3 is published there as its TTS speech before voice conversion, and the training copy is rebuilt from it and the public Bangor corpus with the code in this repository (see the release README).
- **Lost in Transcription Spanish–English development set** (competition data; MDC `cmtj5u8dn006gnz08gjnknbji`, CC-BY-SA-4.0). Used to fine-tune the r3ft Qwen3-ASR member and for evaluation; elsewhere only aggregate statistics of it were used (see the release README). Not redistributed, per the competition rules.
- **DS-3** synthetic code-switched speech (created for this solution; GPL-3.0-or-later; the training copy is voice-converted toward Bangor Miami speakers). Published on Mozilla Data Collective as the TTS speech before voice conversion: https://mozilladatacollective.com/datasets/cmw3utp0g005b06modoh1r9cp (approved 7 Oct 2026).
