# THIRD-PARTY NOTICES — Lost in Transcription: Spanish–Nahuatl track (submission id-3313, "v35")

The original code of this solution is licensed under the **Mozilla Public License 2.0** (`LICENSE`). The solution includes, modifies or
depends on the third-party components below. Each component stays under its own licence. Full licence texts are in `LICENSES/`: `Apache-2.0.txt`, `CC-BY-SA-4.0.txt`.

## 1. Model weights and data files shipped in the submission (`models/`, root)
| Component | Upstream | Licence | What we changed |
|---|---|---|---|
| Omnilingual ASR LLM 7B v2 | Meta `omniASR_LLM_7B_v2` (facebookresearch/omnilingual-asr), official fairseq2 checkpoint `omniASR-LLM-7B-v2.pt` | Apache-2.0 | **Modified**: converted to Hugging Face format (`models/omni7b`); three fine-tuned decoders + encoder LoRA (`models/dec_*`, `models/lora_*`). |
| Omnilingual ASR CTC 7B v2 | Meta `omniASR_CTC_7B_v2`, official fairseq2 checkpoint | Apache-2.0 | **Modified**: converted; LoRA + CTC head (`models/ctc`). |
| 4-gram language model (`models/ctc/lm_4g.arpa`) | ours (KenLM) | MPL-2.0 (ours) | Built from OpenSLR 92 text (with the owner's permission), Tetelancingo and development-set transcripts. |
| Spanish word lists (`leksikon_spa.json`, `spa_kuat.json`) | derived from **wordfreq** (Robyn Speer, https://github.com/rspeer/wordfreq) and Tetelancingo | **CC BY-SA 4.0** (wordfreq data) | Word lists filtered by Zipf frequency (≥ 3.5 and ≥ 4.5). Distributed under CC BY-SA 4.0, with attribution (`NOTICE`). |

## 1b. Files in the training code (`jobs/`)
| Component | Upstream | Licence | What we changed |
|---|---|---|---|
| `jobs/ft_omni/score_official.py` | the organisers' scoring script `score.py` of `drivendataorg/lost-in-transcription-runtime` (public; the repository has no licence file) | organisers' code | **Unmodified**, verbatim copy kept with attribution; used for the development-set WER in training. |
| `jobs/ft_omni/omniASR_tokenizer_written_v2.model` | Meta omnilingual-asr tokenizer asset `omniASR_tokenizer_written_v2` | Apache-2.0 | **Unmodified**. |
| `jobs/ft_omni/peta_v2.tsv` (not included in this repository; rebuild it with `jobs/data_prep/peta_v2.py`) | text of the OpenSLR 92 transcripts (see §3), mapped to our spelling convention | CC BY-NC-SA 3.0 | Derived (spelling convention v2). |

## 2. Software used at inference (provided by the official runtime image, not redistributed)
- pyctcdecode 0.5.0 (Apache-2.0)
- kenlm 0.3.0 (LGPL-2.1)
- torch (BSD-style)
- transformers, safetensors (Apache-2.0)
- librosa (ISC)
- numpy (BSD-3-Clause)

## 3. Data attributions (training data; not redistributed in this repository)
- **Highland Puebla Nahuatl (OpenSLR 92)** — Shi, J., Amith, J. D., et al. (2021), *Highland Puebla Nahuatl speech translation corpus for
  endangered language documentation*, AmericasNLP 2021. CC BY-NC-SA 3.0. Used with written permission of J. D. Amith for this competition,
  including release of the trained models and language model. Publication on Mozilla Data Collective is being arranged by the owner.
- **Zacatlán–Tepetzintla Nahuatl ASR** and **Western Huasteca / Hidalgo Nahuatl** — J. D. Amith. Released by the owner for use in this
  competition (Zacatlán–Tepetzintla: Mozilla Data Collective `cmls27zfd0043ma07mxvsz8zg`; Western Huasteca: publication on Mozilla Data Collective is being arranged by the owner).
- **Western Sierra Puebla / Tetelancingo Nahuatl** and the **development set** — competition data (Mozilla Data Collective).
