[<img src='https://s3.amazonaws.com/drivendata-public-assets/logo-white-blue.png' width='600'>](https://www.drivendata.org/)
<br><br>

[<img src='https://mdc-platform-public.s3.amazonaws.com/comp_images/callout-browse_1.png' width='600'>](https://competitions.mozilladatacollective.com/competitions/group/lost-in-transcription/)

# Mozilla Data Collective: Lost in Transcription

## Goal of the Competition

Automatic Speech Recognition (ASR) technology has yet to catch up with how much of the world speaks every day - in more than one language, often within the same sentence. Code-switching, or moving between two or more languages or varieties within a single conversation, is one of the most common forms of bilingual speech, and it carries meaning, nuance, and identity that neither language can convey on its own.

Monolingual systems built for high-resource languages like English, Spanish, or German have reached near-human performance on some benchmarks, but they have no consistent way to represent a language boundary that shifts mid-utterance. On top of that, the training and benchmark data that exists tends to be monolingual, read rather than spontaneous, and disconnected from the domains that define everyday digital communication.

Closing this gap could advance speech technology for communities underserved by it, and transform vast, inaccessible audio-visual collections held by archives, libraries, and museums into searchable, discoverable assets.

**Lost in Transcription** asked participants to build ASR models for real-world bilingual dialogues in Indonesian-Javanese, Spanish-Nahuatl, and Spanish-English. Submissions were scored by word error rate (WER) on a hidden test set.

## What's in this Repository

This repository contains code from winning competitors in the [Lost in Transcription](https://competitions.mozilladatacollective.com/competitions/group/lost-in-transcription/) challenge on the Mozilla Data Collective competitions platform. Code for all winning solutions is open source under the [Mozilla Public License 2.0 (MPL)](https://www.mozilla.org/en-US/MPL/2.0/).

**Winning code for other DrivenData competitions is available in the [competition-winners repository](https://github.com/drivendataorg/competition-winners).**

## Winning Submissions

### [North American Spanish-English Track](https://competitions.mozilladatacollective.com/competitions/2/lost-in-transcription-sp-en/)

Place | Team or User | Public WER | Private WER | Summary of Model
--- | --- | --- | --- | ---
1st | [inyongkhafid](https://competitions.mozilladatacollective.com/users/inyongkhafid/) | 0.0994 | 0.0996 | Ensembled six ASR model families including Qwen3-ASR, Whisper large-v3 and Qwen3-Omni with a family-weighted word-level ROVER. Training data was the Bangor Miami corpus, the development set and synthetic code-switched speech.
2nd | [victorcf999](https://competitions.mozilladatacollective.com/users/victorcf999/) | 0.1021 | 0.1016 | Combined five fine-tuned and two zero-shot ASR models with ROVER and a weighted confusion network, trained on the development set and the Bangor Miami corpus.

### [Spanish-Nahuatl Track](https://competitions.mozilladatacollective.com/competitions/3/lost-in-transcription-sp-nh/)

Place | Team or User | Public WER | Private WER | Summary of Model
--- | --- | --- | --- | ---
1st | [inyongkhafid](https://competitions.mozilladatacollective.com/users/inyongkhafid/) | 0.3094 | 0.2984 | Fine-tuned Meta's Omnilingual ASR 7B with extra Nahuatl speech from other corpora and a per-variety decoder prompt, then combined four fine-tuned versions of it by weighted word-level voting.
2nd | [siddhantchaudhary036](https://competitions.mozilladatacollective.com/users/siddhantchaudhary036/) | 0.3272 | 0.3161 | Ensembled seven CTC models (omniASR and w2v-BERT 2.0), each decoded with a KenLM language model, and four Whisper LoRA models, combined with word-level ROVER and minimum-Bayes-risk selection.

### [Indonesian-Javanese Track](https://competitions.mozilladatacollective.com/competitions/1/lost-in-transcription-in-jv/)

Place | Team or User | Public WER | Private WER | Summary of Model
--- | --- | --- | --- | ---
1st | [inyongkhafid](https://competitions.mozilladatacollective.com/users/inyongkhafid/) | 0.1992 | 0.2093 | Ensembled six ASR models led by a LoRA fine-tuned Qwen3-Omni-30B-A3B. Training data included 61 hours of synthetic code-mixed conversational speech the winner generated.
2nd | University of Hawaii at Manoa: [scwatson](https://competitions.mozilladatacollective.com/users/scwatson/) | 0.2113 | 0.2164 | Fully fine-tuned Whisper large-v3 in three stages: a broad pass over a large pool of Indonesian and Javanese speech, a short pass over two additional Javanese corpora, then a focus epoch weighted toward the Jember corpus and the development set. Three training runs were averaged into one model.

Additional solution details can be found in the `reports` folder inside the directory for each submission.

**Winners Blog Post: [Meet the winners of the Lost in Transcription Challenge](https://drivendata.co/blog/lost-in-transcription-winners)**
