# OpenSLR 41 — Large Javanese TTS speech corpus (training subset used by UHM, Lost In Transcription IN-JV)

**What it is.** OpenSLR resource 41, "Large Javanese TTS speech corpus" (jv_id female and male sets): studio-quality read Javanese prompts with transcripts, released by Google for TTS research. https://openslr.org/41
**Licence.** CC BY-SA 4.0 (LICENSE file archived in this package). Attribution: Google (see citation in LICENSE).
**What we used.** 5822 clips ≤ 30 s (6.99 h): `manifest.tsv` (file, duration, transcript as distributed); `SHA256SUMS` for the WAVs we hold.
**Preparation.** Downloaded 2026-08-28; manifest built from the corpus index. All audio was decoded to 16 kHz mono PCM-16 WAV; clips longer than 30 s were excluded from training (the trainer's `--max-duration 30` filter). Targets pass through the competition's own normaliser (`training/text_norm.py`, identical to the official `score.py`) with Javanese diacritic folding at load time. The source was used once (×1) in the breadth stage of the two-stage curriculum and once in the focus stage; the breadth stage additionally saw a 24 kbps Opus (voip) re-encoded copy of every clip to match the WhatsApp channel of the test data.
**How to obtain.** https://openslr.org/41 ; this listing holds metadata only.
**Context.** Lost In Transcription: Indonesian-Javanese Track (Mozilla Data Collective / DrivenData, Sept–Oct 2026); prize-finalist submission id-3284 (University of Hawaii at Manoa).
**Contact.** Samuel Watson, University of Hawaii at Manoa
