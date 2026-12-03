# LibriVox-Indonesia read audiobooks, seven languages of Indonesia (training subset used by UHM, Lost In Transcription IN-JV)

**What it is.** LibriVox audiobook recordings with sentence-level text, as distributed by the `indonesian-nlp/librivox-indonesia` Hugging Face dataset (https://huggingface.co/datasets/indonesian-nlp/librivox-indonesia); readings of public-domain books by volunteer readers. The train split we used covers seven languages of Indonesia: Indonesian 5,635 clips, Javanese 728, Balinese 159, Sundanese 140, Acehnese 139, Minangkabau 136, Buginese 124.
**Licence.** CC0 1.0 (dataset card; LibriVox recordings are public domain).
**What we used.** 7061 clips ≤ 30 s (8.61 h): `manifest.tsv` (file, duration, transcript as distributed); `SHA256SUMS` for the 16 kHz WAVs we hold.
**Preparation.** Downloaded 2026-08-28 (`scripts/prepare_open_manifests.py`). All audio was decoded to 16 kHz mono PCM-16 WAV; clips longer than 30 s were excluded from training (the trainer's `--max-duration 30` filter). Targets pass through the competition's own normaliser (`training/text_norm.py`, identical to the official `score.py`) with Javanese diacritic folding at load time. The source was used once (×1) in the breadth stage of the two-stage curriculum and once in the focus stage; the breadth stage additionally saw a 24 kbps Opus (voip) re-encoded copy of every clip to match the WhatsApp channel of the test data.
**How to obtain.** From the Hugging Face dataset above; this listing holds metadata only.
**Context.** Lost In Transcription: Indonesian-Javanese Track (Mozilla Data Collective / DrivenData, Sept–Oct 2026); prize-finalist submission id-3284 (University of Hawaii at Manoa).
**Contact.** Samuel Watson, University of Hawaii at Manoa
