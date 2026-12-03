# OpenSLR 41 — Large Javanese TTS speech corpus (training subset used by UHM, Lost In Transcription IN-JV)

**What it is.** OpenSLR resource 41, "Large Javanese TTS speech corpus" (jv_id female and male sets): studio-quality read Javanese prompts with transcripts, released by Google for TTS research (Sodimana et al., 2018). https://openslr.org/41
**Licence.** CC BY-SA 4.0 (the original LICENSE file is included). Attribution: Google. This package is a re-publication of the subset we used, under the same licence (share-alike).
**Contents.** 5822 clips (6.99 h) as lossless FLAC at the original 48 kHz under `audio/<set>/`, with `manifest.tsv` (file, duration, transcript as distributed). Clips longer than 30 s were excluded from training by the trainer; they are included here unchanged. Targets passed through the competition's own text normaliser at training time; the text in manifest.tsv is as distributed by the source.
**Context.** Lost In Transcription: Indonesian-Javanese Track (Mozilla Data Collective / DrivenData, Sept–Oct 2026); prize-finalist submission id-3284 (University of Hawaii at Manoa). Published at the close of the competition to satisfy the rule that external training data be made available on the Mozilla Data Collective.
**Contact.** Samuel Watson, University of Hawaii at Manoa
