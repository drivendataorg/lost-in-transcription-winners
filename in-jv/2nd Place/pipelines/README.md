# pipelines/

The runners for each training stage, the helpers they call, and the small JSON records ("receipts") that each step wrote when it finished.

Two kinds of script live here:

- **Portable helpers.** The data helpers (`build_stage_manifests.py` and everything under `data_prep/`) take their inputs as arguments and run anywhere. The builder had those paths fixed inside it on our machines, and `prepare_lumajang_asr.py` and `errington_repair/run_alignment.sh` restate for one machine steps that ran across several; each header says how the script relates to our run.
- **Run records.** The shell runners, and the Python drivers that evaluate, decide and assemble models, are our own scripts, prepared for reading: comments added, long lines split, machine addresses replaced by placeholders such as `${MDC2_HOST}`, and the names of folders, lock files and a few options and labels simplified. The same simplified names appear in the path fields of the JSON records; their checksums, counts and timings are as recorded. The commands are as they ran, and they rely on our RAM disks and GPU locks. Read them to see exactly what was done; to run a step yourself, use the numbered commands in the main README (§4).

Every script opens with a header that says which kind it is and what it reads and writes.

**Shorthand used in these files**

| Term | Meaning |
|---|---|
| arm E | the pipeline behind submission id-3228 |
| C2, C2s2 | the two-stage curriculum behind submission 3006; C2s2 is its three-seed average, used as the reference model in paired evaluations |
| 2449 | the earlier submission whose inference payload every later zip reuses |
| champion focus recipe | the focus-epoch recipe (manifest list and trainer flags) of our earlier best single model, submission 1719 |
| stage 1b | the breadth-insert epoch |
| soup | a uniform average of model weights |
| panel372, other512, Betawi-250 | our local evaluation panels: the 372 development clips, 512 TTS-voice clips, and 250 held-out Betawi clips |
| D19 gate | the 12-clip smoke test a zip passes before upload |
| ABBA | paired replays in the official container, run in A-B-B-A order |
| runtime2118 | a 2,118-row run-time rehearsal, used to check wall time and row coverage |
| B1 … B5 | the five checks of arm E's local-panel rule, written down before the run (`decide_E.py`, `eval_E.sh`) |
| C1 | the 21 original stage-1 manifests; C2 is C1 plus the 15 Opus copies |
| `mdc`, `mdc2` … `mdc7`, `${MDC2_HOST}` … | our Jetstream2 GPU machines: `mdc` is the main machine, the others are training and evaluation machines. The names have nothing to do with the Mozilla Data Collective (MDC) |
| Koa | the University of Hawaii cluster where we keep copies of checkpoints |
| D19, D326, D426 … | our own change identifiers, found in a few comments and messages; the text around them explains each one |

## `focus/`

| File | What it is |
|---|---|
| `run_jpsbhv.sh` | The focus recipe as it ran for one seed. Its `MIX` line is the list, and the order, of the 16 focus manifests. Below its header the script is byte for byte as it ran: keep line 1, drop line 2 through the marker line, and the sha256 equals the value recorded for `work/run_jpsbhv.sh` in `stage1_curriculum/train_controller.py`. |

## `stage1_curriculum/` — the breadth stage

| File | What it is |
|---|---|
| `STAGE1_C2_MANIFESTS.json` | The 36 stage-1 manifests with rows, hours and source checksums: the 21 originals in training order, then the 15 Opus copies in source order. Its notes say where the position of each copy in the trainer call is recorded, and how the replay pool of stage 1b was formed. |
| `frozen_data.json`, `source_pins.json` | The freeze of the 21 original stage-1 manifests (C1) and of the 16 focus manifests: per-source counts and checksums, and the checksums of the trainer and the normaliser. In `frozen_data.json`, the checksums under `sources` are those of the source manifests (the same values as in `STAGE1_C2_MANIFESTS.json`), and the checksums under `stage1` and `stage2` are those of the training machines' copies, in which each clip file is named after the sha256 of its content. |
| `base_model_pins.json` | Checksums of the base model's files. |
| `controller_config.json` | The controller's settings and the checksums of its source files. |
| `train_controller.py` | The controller that ran stage 1 and the curriculum's focus epoch on each machine (run record). |
| `native_entry.py` | The wrapper through which the controller starts the trainer; it checks versions, settings and losses and changes no training number. Byte for byte as it ran below its header. |
| `model_integrity.py` | Helpers that hash files and inspect a saved model. Byte for byte as they ran below the header. |
| `DATA_AUDIT.md` | The audit note written on 27 September when the stage-1 data were frozen: row counts, and how the 24 kbps codec setting was chosen. It is kept exactly as written and names a few working files of that run. |

## `arm_E/` — breadth insert and focus epoch of id-3228

| File | What it is |
|---|---|
| `build_stage_manifests.py` | Builds one seed's stage-1b manifest (Errington rows, Lumajang-ASR rows and the seeded replay sample) and the list of the 16 focus manifests. Portable. |
| `run_E.sh` | Trains one seed: stage 1b, then the focus epoch. |
| `run_E_stage2.sh` | The focus epoch on its own, from a stage-1b model already in place. |
| `salvage_stage1b.py` | Assembles the stage-1b model from the last checkpoint when the final save ran out of space. |
| `soup_E.sh` | Averages the three seeds with `scripts/weight_soup.py` and checks the result. |
| `package_E.sh` | Builds the zip with `scripts/package_and_gate.sh` and confirms that only the weights differ from the 2449 payload. |
| `eval_E.sh`, `run_cases_E.py`, `decide_E.py` | The local evaluation: decode the candidate and the reference model on the panels, then apply the decision rule written down beforehand. |
| `gate_E.sh` | Replays the packaged zip in the official container (paired panel replays and the run-time rehearsal). |
| `downstream_E.sh`, `write_delivery_E.py` | The driver that chains soup and evaluation, and the script that writes a one-page summary of the results. The summary's fixed text is our internal hand-off note of 29 September, kept as written. |
| `receipts/<seed>/` | `STAGE_MANIFESTS` (row counts and checksums of the stage-1b manifest and the focus list), `stage1b.receipt` (checksums of the stage-1b model) and `stage2.receipt` (checksums, run time and loss of the focus epoch). Path fields use the short folder names of the runners. |
| `receipts/` | `SOUP.receipt` (the soup's checksum and members), `SOUP_VERIFY` (the soup check), `VERDICT_E` (the local-panel verdict under the rule written down beforehand: every check passed), `PACKAGE` (size and checksum of the submitted archive) and `GATES` (the replays of that archive in the official container). In `GATES`, the tags ending in `_E3` mean the candidate zip, as the header of `gate_E.sh` explains. |

## `data_prep/`

| File | What it is |
|---|---|
| `errington_repair/` | Aligns Prof. Errington's typed transcripts to the recordings and grades each segment by agreement. `run_alignment.sh` runs the stages in order: clean the transcripts (`clean_transcripts.py`, `errington_docx.py`, `apply_mapping_fix.py`), cut windows at pauses (`windows.py`, `make_segments.py`), compute aligner emissions (`mms_emit.py`), align (`ctc_align.py`, `ctc_viterbi.py`, `anchor.py`), transcribe with a recogniser (`decode.py`), cut candidate clips (`make_clips.py`), grade them (`tiering.py`, `tiering3.py`, `merge_tiers.py`) and export (`export_final.py`). `common.py` holds shared text helpers; `recovery.py` compares the result with an earlier selection. |
| `prepare_lumajang_asr.py`, `tools/fa_cut.py` | Prepare the Lumajang-ASR corpus: short recordings are kept whole, long ones are cut at pauses with a forced aligner and kept when the alignment score clears a calibrated bar. |
| `READY_lumajang_asr.json` | The record of that preparation: counts, hours, parameters and checksums. |
| `tier80c_segments.tsv` | The 981 tier80c segments with their source video and start and end offsets. |
