# Winner solution documentation

Lost in Transcription - Spanish-English track  
Submission 3378: `whisper_cn_alite_omni_v3`  
Victor Callejas Fuentes - 30 October 2026

Official leaderboard WER: **0.1021 public**, **0.1016 private**.

## 1. Mini-bio and profession

I’m Victor Callejas Fuentes, a data scientist from Alicante, Spain. [LinkedIn](https://www.linkedin.com/in/victor-callejas-fuentes/).

## 2. Motivation for participating

I enjoy ML competitions as a practical way to explore new data types and problems, learn state-of-the-art methods, and develop my skills through experimentation. This challenge let me study speech recognition for Spanish-English code-switching.

## 3. High-level approach and why it worked

### At a glance

- **Seven ASR members:** five fine-tuned models and two zero-shot models provide complementary word choices.
- **Data:** official SP-EN dev and Bangor Miami; four Miami conversations are held out from weight training.
- **Fusion:** equal-weight **ROVER3** with a medoid pivot, followed by a weighted **confusion network** with margin 0.3.
- **Local inference:** the full pipeline runs offline, ending with ordered text post-processing.

### Data

Training uses official SP-EN dev and Bangor Miami. CHAT transcripts are cleaned, merged into windows up to 25 seconds with gaps up to 1.5 seconds, and cut to mono 16 kHz FLAC. Four Miami conversations are held out: herring1, sastre3, zeledon9 and herring14. Whisper uses the remaining 7,124 segments; Omni’s filters retain 7,098 Miami and 150 dev rows.

### Models

| Member | Base model | Training | CN weight |
|---|---|---|---:|
| v2b | OpenAI Whisper large-v3 | LoRA; seed 0; dev x5 | 0.25 |
| s1 | OpenAI Whisper large-v3 | LoRA; seed 1; dev x5 | 0.25 |
| dev10 | OpenAI Whisper large-v3 | LoRA; dev x10 | 0 |
| turbo | OpenAI Whisper large-v3-turbo | LoRA; dev x5 | 2 |
| Omni | Meta omniASR-CTC-1B-v2 | Full fine-tuning | 1 |
| Parakeet | NVIDIA Parakeet TDT 0.6B v3 ONNX | Zero-shot | 2 |
| Qwen3-ASR | Alibaba Qwen3-ASR-1.7B | Zero-shot | 1.5 |

Dev10 acts through the ROVER pivot despite its zero direct CN weight.

### Training

Whisper uses LoRA rank 32/alpha 16, 300 steps, batch 4 with accumulation 8, learning rate 1e-4 and label smoothing 0.1. Dev is repeated five times (dev10: ten); v2b and s1 use seeds 0 and 1. A bilingual prompt is used on half the training samples. Inference uses Spanish, no prompt, beam 5, FP16, batch 8 and VAD, with an empty-output retry without VAD. Omni uses FP16, AdamW8bit, seed 42 and the last checkpoint at 1,600 steps; inference chunks are 30 seconds with 2-second overlap.

### Fusion

Equal-weight ROVER combines v2b, s1 and dev10 using a medoid pivot. Confusion-network fusion aligns every member to that hypothesis. Direct weights are 0.25/0.25/0/2/2/1.5/1 for v2b/s1/dev10/turbo/Parakeet/Qwen/Omni; the pivot has weight 1, temperature is 1 and margin is 0.3. Dev10 contributes through ROVER.

### Post-processing

The final rules are I, iprotect and apos: English-pronoun capitalization, protection from the scorer’s sentence-boundary lowercasing, and apostrophe normalization.

## 4. Useful figures and measured results

The figures show the final inference stages and member WER on Miami564 after the final text rules.

![Figure 1: Audio-to-transcript pipeline, including ROVER3 and direct CN votes.](figures/ensemble.svg)

![Figure 2: Miami564 selection panel (held out from weight training, used for selection).](figures/miami-wer.svg)

| Evaluation | Errors / words | WER | Role |
|---|---:|---:|---|
| Official public leaderboard | - | 0.1021 | Submission 3378 |
| **Official private leaderboard** | **-** | **0.1016** | **Submission 3378** |
| Dev155 | 353 / 4,994 | 0.0707 | Seen in final training |
| Miami564 | 3,660 / 20,841 | 0.1756 | Held out from weight training; used for selection |

Direct WSL inference and the offline official runtime produce the same dev155 CSV. The local panels have the roles above; the public/private figures are the original competition results.

## 5. Three important code excerpts

### A. LoRA adaptation

`src/training/train_whisper_lora.py`, lines 290-295:

```python
    model = WhisperForConditionalGeneration.from_pretrained(a.base, torch_dtype=dtype).cuda()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=0.05,
                                             target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
```

Low-rank updates adapt attention and feed-forward layers while retaining the pretrained representation. Gradient checkpointing reduces activation memory.

### B. Conservative word replacement

`src/historical_inference_3378/cn_fuse.py`, lines 111-118:

```python
            if i < len(self.pivot):
                d = S.get(("p", i), {})
                keep = self.pivot[i]
                cur = d.get(keep, 0.0)
                alt, asc = max(((w_, v) for w_, v in d.items() if w_ != keep), key=lambda kv: kv[1], default=(None, -1.0))
                choice = alt if (alt is not None and asc - cur > thr) else keep
                if choice:
                    out.append(choice)
```

The best alternative replaces a pivot word only when its weighted support exceeds the pivot by the frozen threshold. An empty alternative can delete a word.

### C. Ordered postprocessing

`src/historical_inference_3378/postproc.py`, lines 38-41:

```python
def apply(text: str, rules: list[str]) -> str:
    for r in rules:
        text = RULES[r](text)
    return " ".join(text.split())
```

Applying I, iprotect and apos in order matches the scorer’s text conventions and normalizes whitespace.

## 6. Hardware, software and running time

**CPU:** AMD Ryzen 9 7900X3D, 12 cores (local); competition host CPU unavailable.

**GPU:** RTX 4090 24 GB (local); A100 80 GB (competition inference).

**Memory:** 63.2 GiB local RAM; competition host RAM unavailable.

**OS:** Ubuntu Linux under WSL2 locally; Linux competition runtime; Python 3.12.14 locally.

**Train duration:** Recent recipe runs to the final training step:

| Member | Hardware | Minutes |
|---|---|---:|
| Whisper large-v3 LoRA (v2b; s1 and dev10 use the same recipe) | RTX 4090 | 47.9 |
| turbo | RTX 4090 | 29.8 |
| Omni | RTX 4090 | 40.0 |

S1 and dev10 use the same recipe. Original Omni run: ~3.3 h on a T4.

**Inference duration:** Competition: 592 clips in 1,712 s on A100 80 GB. Dev155 on RTX 4090: 404.3 s direct WSL; 473.6 s container (prior validated executions).

Recent training times measure recipe executions, not the original winning runs; they exclude preparation, conversion and export. Dev inference times exclude setup and archive extraction. Sources and timing scopes are recorded in `docs/evidence/timing-and-experiments.json`.

## 7. Practical requirements and quirks

Use the locked environment and ordered cuDNN setup: CUDA12/13 wheels overlap, so the installer restores CUDA12 cuDNN 9.24.0.43 last and checks ten library hashes. Stage WSL packaging on the Linux filesystem. The original code falls back to ROVER on missing members or time exhaustion; the wrapper requires complete seven-member fusion and zero decode errors. Silence can still produce words.

Training-manifest and evaluation-reference quoting conventions differ; use the supplied preparation scripts. The model ZIP preserves the organizer-provided model and source files in a newly packed container. Full file hashes are included.

## 8. Tools for preparation or exploratory analysis

Coding assistants were used for code implementation and review. Final inference runs entirely locally, with no hosted-model or API calls. Exploratory notebooks and terminal scripts were used during development; the preparation code needed to reproduce the solution is included.

## 9. Evaluation beyond WER

I checked individual member outputs, coverage of audio IDs, fallback/decode errors, runtime, and the effect of fusion and postprocessing. Validation used speaker folds on dev and four held-out Miami conversations. The short and concatenated long-audio panels reuse Miami material. Data preparation, source/model hashes and offline execution were also checked.

## 10. Approaches excluded from the final workflow

- **Whisper full fine-tuning:** worse than the LoRA baseline on both held-out dev speakers; not adopted.
- **Contrastive training:** completed controlled runs but missed the predeclared improvement threshold.
- **Parakeet and Qwen fine-tuning:** individual models improved in some evaluations, but neither passed the ensemble selection gate. The final members remain zero-shot.
- **Other zero-shot models:** Granite had high dev WER (0.6197); Canary, VibeVoice and Cohere did not pass the ensemble contribution checks.
- **LoRA averaging:** tested checkpoint and effective-delta averages; gains were within uncertainty or missed the adoption threshold.
- **SpeechCollage and code-switch-density sampling:** executed augmentation/sampling pilots; neither passed its selection gate.

## 11. Further work

I would add more independent conversation-level evaluation, improve supervision around repetitions and disfluencies, and study code-switch boundaries and long-form continuity. I would also test calibration, distillation and smaller ensembles under a fixed validation protocol.

## 12. Simplifications and speedups

| Variant | Miami564 WER | Est. inference time | Speed-up |
|---|---:|---:|---:|
| Full ensemble | 0.1756 | 1,712 s (measured) | 1.00x |
| ROVER3 only | 0.1807 | ~1,027 s | ~1.67x |
| dev10 only | 0.1811 | ~312 s | ~5.5x |
| Without Qwen | Not measured | ~1,219 s | ~1.40x |

The 3378 log records Whisper x3 1,027 s, turbo 135 s, Omni 32 s, Qwen 493 s and CPU Parakeet 409.6 s in parallel; total 1,712 s.

Times except the full ensemble are projections from the 3378 log, not measured end-to-end runs.
