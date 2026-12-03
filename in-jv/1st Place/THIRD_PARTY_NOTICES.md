# THIRD-PARTY NOTICES — Lost in Transcription: Indonesian–Javanese track (submission id-3478, "v24-WS")
<!-- DRAFT 3 Oct 2026 (jv session). Rows marked TODO are verified against the upstream page before release. -->

The original code of this solution is licensed under the **Mozilla Public License 2.0** (`LICENSE`). The solution includes, modifies or
depends on the third-party components below. Each component stays under its own licence. Full licence texts go in `LICENSES/`.

## 1. Model weights shipped in `submission.zip` (`assets/`)
| Component | Upstream | Licence | What we changed |
|---|---|---|---|
| Qwen3-Omni-30B-A3B-Instruct (thinker) | `Qwen/Qwen3-Omni-30B-A3B-Instruct` @ `26291f793822` | Apache-2.0 | **Modified**: LoRA fine-tuning (3 seeds, merged), final stage on the development set, FP8_DYNAMIC quantisation with llm-compressor (`assets/model`). |
| Qwen3-ASR-1.7B (2 models) | `Qwen/Qwen3-ASR-1.7B` @ `7278e1e70fe2` | Apache-2.0 | **Modified**: full fine-tunes (`assets/model_qwen`, `assets/model_qwen_pod`). |
| Omnilingual ASR LLM 7B v2 | Meta `omniASR_LLM_7B_v2` (facebookresearch/omnilingual-asr), official fairseq2 checkpoint `omniASR-LLM-7B-v2.pt` | Apache-2.0 | **Modified**: converted to Hugging Face format, LoRA + decoder fine-tune (`assets/model_omniasr7`). |
| Whisper large-v3 | `openai/whisper-large-v3` @ `06f233fe06e7` (downloaded 2 Oct 2026; last upstream change 12 Aug 2024) | Apache-2.0 (weights) · MIT (openai/whisper code) | **Modified**: LoRA fine-tune, merged, converted to CTranslate2 (`assets/model_whisper2`). |
| faster-whisper large-v3 | `Systran/faster-whisper-large-v3` @ `edaa852ec7e1` | MIT | **Unmodified** (`assets/model_whisper`). |

## 2. Third-party software shipped in the package
| Component | Upstream | Licence | Notes |
|---|---|---|---|
| flash-attention 2.8.3 wheel (`flash_attn-2.8.3+cu130torch2.11-cp312`) | Dao-AILab/flash-attention; prebuilt by mjun0812 (flash-attention-prebuild-wheels v0.9.4) | BSD-3-Clause | **Unmodified**; unpacked at run time. |
| Official text normaliser (`lib_teks.py`) | official scoring normaliser published by the organisers (`drivendataorg/lost-in-transcription-runtime`, public; the repository has no licence file) | organisers' code | Verbatim copy, kept with attribution for reproducibility; can be replaced by a download step if the organisers prefer. |
| `omni_hf.py` | our re-implementation of the omniASR LLM architecture with transformers modules (Wav2Vec2Model + LlamaModel); no upstream source file copied | MPL-2.0 (ours) | Conventions checked against fairseq2 0.6. |

## 3. Software used for training and inference (installed, not redistributed)
- torch (BSD-style)
- transformers, peft, accelerate, safetensors, vLLM 0.23, llm-compressor (Apache-2.0)
- qwen-asr (Apache-2.0)
- CTranslate2, faster-whisper (MIT)
- librosa (ISC)
- soundfile, numpy (BSD-3-Clause)
- Synthetic data tools:
  - VoxCPM2 TTS (`openbmb/VoxCPM2` @ `32279effe8c1`, Apache-2.0), with our own LoRA adapter
  - Gemma 4 26B-A4B (`google/gemma-4-26B-A4B-it`, Apache-2.0; run locally as the Q4_K_M GGUF `google_gemma-4-26B-A4B-it-Q4_K_M.gguf` from `bartowski/google_gemma-4-26B-A4B-it-GGUF`)
  - llama.cpp (MIT)

## 4. Data attributions (training data; not redistributed in this repository)
- **OpenSLR 35** — Kjartansson et al. (2018), *Crowd-Sourced Speech Corpora for Javanese, Sundanese, Sinhala, Nepali, and Bangladeshi Bengali*,
  SLTU 2018. CC BY-SA 4.0. Our unmodified MDC copy: https://mozilladatacollective.com/datasets/cmuwuxgta009d07mfzupkk4b0.
- **OpenSLR 41** — Sodimana et al. (2018), *A Step-by-Step Process for Building TTS Voices Using Open Source Data and Framework for Bangla,
  Javanese, Khmer, Nepali, Sinhala, and Sundanese*, SLTU 2018. CC BY-SA 4.0. Our unmodified MDC copy: https://mozilladatacollective.com/datasets/cmuwux5uv009b08o5bjtelh4s.
- **TTS Central Javanese** — Fithrotunnisa, R. (2026), Mozilla Data Collective `cml5bn4k900aame07u0rwidcg`. CC-BY-SA-4.0. Used with the
  owner's permission (30 Sep 2026).
- **Synthetic Javanese–Indonesian speech** (ours) — https://mozilladatacollective.com/datasets/cmut2t2wg02binv074906cueh, CC BY-SA 4.0.
- **Jember Javanese Spontaneous Speech Corpus** and the **development set** — competition data (Mozilla Data Collective).
- **Common Voice** Spontaneous 4.0 (jv) and Scripted 26.0 (id) — CC0-1.0 (Mozilla Data Collective).
- **Podcasts** *Homostoria* and *Hari Minggoean* — CC-BY-SA-4.0 (Mozilla Data Collective).
