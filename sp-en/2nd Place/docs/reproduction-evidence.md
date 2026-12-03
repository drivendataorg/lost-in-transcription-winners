# Submission 3378: validation evidence

This release contains the seven-model Spanish-English solution. `configs/original_3378_files.json` records full SHA-256 values for 41 model files, nine inference files and 28 outer package entries. The original 3378 files are verified by full SHA-256. `submission.zip` is a new container preserving those payloads; its SHA-256 is `7c602d0cd5b98c0b5c764852bf2c269380a9a0c1b8a63194914c9d4a5346585f`.

## Results

| Evaluation | Errors / words | WER |
|---|---:|---:|
| Original official public leaderboard | - | 0.1021 |
| Original official private leaderboard | - | 0.1016 |
| Dev155 | 353 / 4,994 | 0.0706848218 |
| Miami564 selection panel | 3,660 / 20,841 | 0.1756153735 |

Dev was included in final model training. Miami’s four validation conversations were excluded from weight training and used for model/fusion selection. The leaderboard figures are the original competition scores.

## Execution checks

- A clean source extraction and fresh Python 3.12.14 environment restored and verified all 41 model files.
- The original-profile packager passed CRC and retained all 28 original payload entries.
- Direct WSL and a fresh, network-disabled official-runtime container both completed 155/155 clips, all seven members, zero decode errors and zero member-failure fallbacks.
- Both produced CSV SHA-256 `f43c878d14193413bdbe09fe91c56933db20ad70926c3602bfc8615febb09af8`; the pinned official scorer returned 353/4,994 errors.
- Decoder time was 404.3 s direct and 473.6 s in the container, excluding setup/extraction.
- CHAT preparation matched all 7,688 reference rows; all three Omni manifests matched their full hashes. Dev reference CSV and audio hashes also matched.
- Training execution/resume checks and source/vendor integrity tests passed. Their reports are retained in `docs/evidence/`.

## Runtime and provenance

The public runtime is fixed at commit `3087188064b854edb72115fa8602d5b392bd7d44`; the historical competition image digest is unavailable. The supplied reference Docker layer preserves the tested parent’s 281 package versions and ten cuDNN library bytes, and adds an ordered reinstall plus verifier. The full-dev GPU result is reused from that identical runtime payload; the layer also passed a fresh offline-container hash check. See `reference-image-equivalence.json`.

The original profile uses the exact inference snapshot, original vendor bundle and full model hashes. Complete original Whisper training timings and historical host CPU/RAM are unavailable. The executable instructions and model weights are sufficient for inference on new audio without retraining.

Model weights: `submission.zip` contains the original 3378 payloads and is sufficient for inference. Training generates new adapters.

## Current validation

The original inference source and model payloads are verified by full SHA-256. The dev155 CSV hash is `f43c878d14193413bdbe09fe91c56933db20ad70926c3602bfc8615febb09af8`; all seven members completed with zero decode errors or member-failure fallbacks. Default packaging matched all 28 original payload hashes. Current CPU integrity, model-verification and training smoke checks are recorded in `cleanup-validation.json`.
