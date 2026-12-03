"""Recipe builder: hashed, reproducible training sets with per-variety oversampling and leakage guards.

Source: competition code, originally `src/data/prepare_data.py`; logic unchanged (comments scrubbed, paths adapted to this archive).

Stage 1/3 - build a versioned, training-ready dataset in the Modal Volume.

Reads the raw datasets ingested by `src/data/ingest_data.py` and produces a derived dataset
keyed by a *recipe id* (a hash of every choice that affects its content), so runs stay
comparable and reproducible:

    /data/derived/<recipe_id>/
      recipe.json        # the frozen recipe (+ resolved package versions)
      split.json         # frozen dev train/val split, by convo_id
      train.jsonl        # Tetelancingo (all splits) + dev-train, oversampled
      val.jsonl          # frozen dev-val slice - never trained on
      audio16k/...       # 16 kHz mono int16 wav (Whisper's expected rate)
      diagnostics.txt    # orthography fingerprints + counts, to sanity-check the mapper

What it does, and why:
  * Maps Tetelancingo's `sentence` column into the competition orthography (recipe A),
    protecting Spanish/named-entity tokens via `lid_tokens`. Dev transcripts are already
    in the target convention, so they only get light hygiene.
  * Splits dev by conversation (never by clip) so no speaker/conversation leaks into val.
  * Resamples 48 kHz -> 16 kHz mono once, up front, so training doesn't re-decode audio
    every epoch.
  * Drops clips longer than 30 s from TRAINING only. Whisper's feature extractor truncates
    at 30 s, and truncated audio paired with a full transcript teaches the model to delete
    words. Val keeps its long clips; `evaluate.py` chunks them instead.

Run (later):
    modal run src/data/prepare_data.py                    # recipe A (default)
    modal run src/data/prepare_data.py --ortho-recipe B   # spontaneous-orthography variant
    modal run src/data/prepare_data.py --force            # rebuild audio even if cached
"""

from __future__ import annotations

from pathlib import Path

import modal

import pipeline_lib as lib

app = modal.App("nahuatl-prepare-data")

data_vol = modal.Volume.from_name(lib.DATA_VOLUME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")  # mp3 decoding fallback for librosa/audioread
    # versions recorded in configs/recipes/*/recipe.json ("versions")
    .pip_install("pandas==3.0.6", "numpy==2.5.3", "librosa==1.0.0", "soundfile==0.14.0")
    .add_local_python_source("pipeline_lib")
)


def _load_audio_16k(path: str):
    """Decode any input (mp3/wav, 48 kHz) to 16 kHz mono float32."""
    import librosa

    audio, _ = librosa.load(path, sr=lib.TARGET_SR, mono=True)
    return audio


def _write_wav16(audio, dest: Path) -> None:
    import numpy as np
    import soundfile as sf

    dest.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(audio, -1.0, 1.0)
    sf.write(str(dest), (clipped * 32767).astype("int16"), lib.TARGET_SR, subtype="PCM_16")


@app.function(
    image=image,
    volumes={lib.DATA_MOUNT: data_vol},
    timeout=60 * 60 * 2,
    cpu=8.0,
)
def prepare(recipe_payload: dict, force: bool = False) -> dict:
    import pandas as pd

    recipe = lib.DataRecipe(**recipe_payload)
    recipe_id = recipe.recipe_id
    out_dir = Path(lib.DERIVED_ROOT) / recipe_id
    audio_dir = out_dir / "audio16k"
    lib.log(f"[recipe] {recipe_id}  ortho={recipe.ortho_recipe}  -> {out_dir}")
    lib.log(f"[recipe] force={force}  max_train_s={recipe.max_train_seconds}  "
            f"dev_repeat_per_variety={recipe.dev_train_repeat_per_variety} "
            f"(fallback={recipe.dev_train_repeat})")

    # ---------------------------------------------------------------- dev split
    dev = pd.read_csv(lib.DEV_META, sep="\t")
    dev = dev[["audio_filename", "speaker", "transcript", "language", "convo_id"]].copy()
    dev["transcript"] = dev["transcript"].fillna("").astype(str)
    dev["convo_id"] = dev["convo_id"].astype(str)

    convo_to_variety = (
        dev.drop_duplicates("convo_id").set_index("convo_id")["language"].to_dict()
    )
    split = lib.build_dev_split(
        convo_to_variety, seed=recipe.split_seed, val_per_variety=recipe.val_per_variety
    )
    val_convos = set(split["val"])
    lib.log(
        f"[split] dev convos: {len(split['train'])} train / {len(split['val'])} val "
        f"(val convos: {sorted(val_convos)})"
    )

    # Speaker-disjoint diagnostic override (see pipeline_lib.build_speaker_disjoint_split):
    # for any variety listed in recipe.heldout_speaker, ignore the convo-based plan above
    # and decide train/val membership by CLIP id via speaker id instead. Empty by default.
    val_clip_ids: set[str] = set()
    train_clip_ids: set[str] = set()
    if recipe.heldout_speaker:
        dev_rows_for_split = [
            {"id": r.audio_filename, "variety": r.language, "speaker": r.speaker}
            for r in dev.itertuples()
        ]
        speaker_split = lib.build_speaker_disjoint_split(dev_rows_for_split, recipe.heldout_speaker)
        val_clip_ids = set(speaker_split["val"])
        train_clip_ids = set(speaker_split["train"])
        lib.log(
            f"[split] speaker-disjoint override for {list(recipe.heldout_speaker)}: "
            f"{len(train_clip_ids)} train clips / {len(val_clip_ids)} val clips"
        )

    # ---------------------------------------------------------------- build rows
    train_rows: list[dict] = []
    val_rows: list[dict] = []
    stats = {
        "tetel_total": 0,
        "tetel_dropped_long": 0,
        "tetel_dropped_empty": 0,
        "dev_train": 0,
        "dev_val": 0,
        "dev_dropped_long_train": 0,
        "audio_converted": 0,
        "audio_cached": 0,
        "audio_failed": 0,
    }

    def convert(src: str, rel_dest: str) -> tuple[str, float] | None:
        """Return (path, duration_seconds) for the 16 kHz copy, converting if needed."""
        dest = audio_dir / rel_dest
        if dest.exists() and not force:
            import soundfile as sf

            stats["audio_cached"] += 1
            return str(dest), float(sf.info(str(dest)).duration)
        try:
            audio = _load_audio_16k(src)
        except Exception as exc:  # noqa: BLE001 - one bad clip shouldn't kill the run
            lib.log(f"[warn] decode failed {Path(src).name}: {type(exc).__name__}")
            stats["audio_failed"] += 1
            return None
        _write_wav16(audio, dest)
        stats["audio_converted"] += 1
        return str(dest), len(audio) / lib.TARGET_SR

    def augment(src_path: str, stem: str, rep_index: int) -> str:
        """Return the path to a speed/pitch-perturbed copy of an already-16kHz wav,
        writing it once and reusing it on subsequent runs (deterministic seed per
        stem+rep_index, so re-running prepare_data.py with the same recipe reproduces
        byte-identical augmented files, same caching contract as convert())."""
        import random

        import soundfile as sf

        dest = audio_dir / "dev_aug" / f"{stem}_aug{rep_index}.wav"
        if dest.exists() and not force:
            stats["audio_cached"] += 1
            return str(dest)
        audio, _ = sf.read(src_path, dtype="float32")
        rng = random.Random(f"{recipe.augment_seed}:{stem}:{rep_index}")
        augmented = lib.augment_audio(
            audio, rng,
            speed_range=recipe.augment_speed_range,
            pitch_semitones=recipe.augment_pitch_semitones,
        )
        _write_wav16(augmented, dest)
        stats["audio_converted"] += 1
        return str(dest)

    # --- Tetelancingo: all splits are training material for us -----------------
    tetel = pd.read_csv(lib.TETEL_META, sep="\t")
    for col in ("sentence", "original_sentence", "spanish_sentence", "lid_tokens", "split"):
        if col in tetel.columns:
            tetel[col] = tetel[col].fillna("").astype(str)
    tetel = tetel[tetel["split"].isin(recipe.use_tetel_splits)]
    lib.log(f"[tetel] {len(tetel)} rows (splits={list(recipe.use_tetel_splits)})")
    audio_start = lib.elapsed_seconds()

    for i, row in enumerate(tetel.itertuples(), start=1):
        stats["tetel_total"] += 1
        text = lib.to_competition_orthography(
            row.sentence, row.original_sentence, row.lid_tokens, recipe.ortho_recipe
        )
        if recipe.drop_empty_text and not text.strip():
            stats["tetel_dropped_empty"] += 1
            continue
        converted = convert(f"{lib.TETEL_AUDIO}/{row.audio_file}", f"tetel/{row.audio_file}")
        if converted is None:
            continue
        path, duration = converted
        if duration > recipe.max_train_seconds:
            stats["tetel_dropped_long"] += 1
            continue
        train_rows.append(
            {
                "id": row.audio_file,
                "audio": path,
                "text": text,
                "source": "tetel",
                "variety": "nhi",
                "speaker": str(getattr(row, "speaker", "")),
                "duration": round(duration, 3),
            }
        )
        if i % 250 == 0:
            lib.log(
                f"[tetel] {lib.format_eta(i, len(tetel), lib.elapsed_seconds() - audio_start)}"
                f"  converted={stats['audio_converted']} cached={stats['audio_cached']}"
            )

    # --- Cross-variety Nahuatl pretraining data (nhn/nhq, optional) -------------
    # Tagged variety="crossvar" (not azz/nhi/nhw) - excluded from the per-variety balance
    # accounting since it isn't one of the scored dev varieties, just auxiliary phonology
    # signal for a base model that has never seen ANY Nahuatl. See
    # the project notes for why nhn/nhq (closer to azz) were chosen over
    # nhg (same family as our existing nhi/Tetelancingo data, no new signal) and the
    # orthography-mapping tradeoff (recipe B: hu->u, tz->ts only - lighter touch than
    # recipe A's full k/s/j remapping, since this corpus has no lid_tokens column to
    # protect Spanish loanwords from being mis-mapped).
    stats["crossvar_total"] = 0
    stats["crossvar_dropped_long"] = 0
    stats["crossvar_dropped_empty"] = 0
    if recipe.crossvar_max_rows and Path(lib.CROSSVAR_META).exists():
        crossvar = pd.read_csv(lib.CROSSVAR_META, sep="\t")
        crossvar["text"] = crossvar["text"].fillna("").astype(str)
        if len(crossvar) > recipe.crossvar_max_rows:
            crossvar = crossvar.sample(
                n=recipe.crossvar_max_rows, random_state=recipe.split_seed
            ).reset_index(drop=True)
        lib.log(f"[crossvar] {len(crossvar)} rows (nhn/nhq, capped at {recipe.crossvar_max_rows})")
        cv_start = lib.elapsed_seconds()
        for i, row in enumerate(crossvar.itertuples(), start=1):
            stats["crossvar_total"] += 1
            text = lib.light_ortho_map(lib.clean_text(row.text))
            if recipe.drop_empty_text and not text.strip():
                stats["crossvar_dropped_empty"] += 1
                continue
            converted = convert(f"{lib.CROSSVAR_AUDIO}/{row.audio_file}", f"crossvar/{row.audio_file}")
            if converted is None:
                continue
            path, duration = converted
            if duration > recipe.max_train_seconds:
                stats["crossvar_dropped_long"] += 1
                continue
            train_rows.append(
                {
                    "id": row.audio_file,
                    "audio": path,
                    "text": text,
                    "source": "crossvar",
                    "variety": "crossvar",
                    "speaker": "",
                    "duration": round(duration, 3),
                }
            )
            if i % 200 == 0:
                lib.log(f"[crossvar] {lib.format_eta(i, len(crossvar), lib.elapsed_seconds() - cv_start)}")

    # --- Extra Amith/Pugh ASR corpora (optional, capped in hours) --------------
    # Text is mapped by lib.amith_to_competition (vowel length dropped, w->u, h->j except
    # ch, *Spanish** kept, fillers/truncations dropped). See the project notes.
    for name, max_hours in sorted(recipe.extra_sources.items()):
        if not max_hours or float(max_hours) <= 0:
            continue
        extra_rows, extra_stats = lib.load_amith_cv_rows(
            name, float(max_hours), seed=recipe.split_seed, max_seconds=recipe.max_train_seconds
        )
        stats[f"extra_{name}"] = extra_stats
        lib.log(f"[{name}] {extra_stats}")
        ex_start = lib.elapsed_seconds()
        import soundfile as sf

        trusted = bool(lib.EXTRA_SOURCES[name].get("native16k"))
        for i, row in enumerate(extra_rows, start=1):
            if trusted:  # our own builder wrote 16 kHz mono clips; TSV duration is exact
                if row["duration"] <= recipe.max_train_seconds:
                    train_rows.append(dict(row))
                continue
            # These corpora ship 16 kHz mono FLAC already (EDA): reference the source file
            # directly (lib.load_wav16 reads FLAC) instead of re-encoding ~10k clips into
            # every recipe folder. Anything else still goes through convert().
            try:
                info = sf.info(row["audio"])
                native = info.samplerate == lib.TARGET_SR and info.channels == 1
            except Exception:  # noqa: BLE001 - missing/corrupt file: skip like convert()
                stats["audio_failed"] += 1
                continue
            if native:
                path, duration = row["audio"], float(info.duration)
            else:
                converted = convert(row["audio"], f"{name}/{Path(row['audio']).stem}.wav")
                if converted is None:
                    continue
                path, duration = converted
            if duration > recipe.max_train_seconds:
                continue
            train_rows.append({**row, "audio": path, "duration": round(duration, 3)})
            if i % 1000 == 0:
                lib.log(f"[{name}] {lib.format_eta(i, len(extra_rows), lib.elapsed_seconds() - ex_start)}")

    # --- Dev: train portion (azz/nhw coverage) + frozen val --------------------
    for i, row in enumerate(dev.itertuples(), start=1):
        text = lib.clean_text(row.transcript)  # dev is already the target convention
        if row.language in recipe.heldout_speaker:
            is_val = row.audio_filename in val_clip_ids
        else:
            is_val = row.convo_id in val_convos
        stem = Path(row.audio_filename).stem  # mp3 -> wav, without a double extension
        converted = convert(f"{lib.DEV_CLIPS}/{row.audio_filename}", f"dev/{stem}.wav")
        if converted is None:
            continue
        path, duration = converted
        entry = {
            "id": row.audio_filename,
            "audio": path,
            "text": text,
            "source": "dev",
            "variety": row.language,
            "speaker": str(row.speaker),
            "convo_id": row.convo_id,
            "duration": round(duration, 3),
        }
        if is_val:
            val_rows.append(entry)  # keep long clips; evaluate.py chunks them
            stats["dev_val"] += 1
            if not recipe.dev_all_train:
                continue
            # final-model recipe: the val clip ALSO trains (see DataRecipe.dev_all_train)
        if recipe.drop_empty_text and not text.strip():
            continue
        if duration > recipe.max_train_seconds:
            stats["dev_dropped_long_train"] += 1
            continue
        # Oversample dev-train PER VARIETY, not with one global multiplier - azz and nhw
        # have different base clip counts (119 vs 68) but need similar target shares (30.4%
        # vs 35.9% of the true test mix), so a single repeat count cannot balance both at
        # once alongside Tetelancingo's fixed 2,681 nhi rows. See the variety mismatch this
        # fixes in the project notes (submission 1: 83% nhi / 6% nhw trained
        # vs 34%/36% true test share).
        repeat = recipe.dev_train_repeat_per_variety.get(row.language, recipe.dev_train_repeat)
        n_repeat = max(1, int(repeat))
        train_rows.append(dict(entry))  # copy 1 is always the untouched original
        for rep_index in range(1, n_repeat):
            if recipe.augment_repeats:
                aug_entry = dict(entry)
                aug_entry["audio"] = augment(entry["audio"], stem, rep_index)
                train_rows.append(aug_entry)
            else:
                train_rows.append(dict(entry))
        stats["dev_train"] += 1
        if i % 100 == 0:
            lib.log(f"[dev] {i}/{len(dev)} processed "
                    f"(train={stats['dev_train']} val={stats['dev_val']})")

    # ---------------------------------------------------------------- write out
    lib.write_jsonl(out_dir / "train.jsonl", train_rows)
    lib.write_jsonl(out_dir / "val.jsonl", val_rows)
    lib.write_json(out_dir / "split.json", {"convo_to_variety": convo_to_variety, **split})

    recipe_doc = recipe.to_dict()
    recipe_doc["versions"] = lib.installed_versions(["librosa", "soundfile", "pandas", "numpy"])
    lib.write_json(out_dir / "recipe.json", recipe_doc)

    # ---------------------------------------------------------------- diagnostics
    train_text = [r["text"] for r in train_rows]
    val_text = [r["text"] for r in val_rows]
    tetel_text = [r["text"] for r in train_rows if r["source"] == "tetel"]

    variety_counts: dict[str, int] = {}
    for r in val_rows:
        variety_counts[r["variety"]] = variety_counts.get(r["variety"], 0) + 1
    train_variety: dict[str, int] = {}
    for r in train_rows:
        train_variety[r["variety"]] = train_variety.get(r["variety"], 0) + 1

    report = [
        f"recipe_id: {recipe_id}",
        f"ortho_recipe: {recipe.ortho_recipe} (version {recipe.ortho_version})",
        "",
        f"train rows: {len(train_rows)} (incl. dev oversampling x{recipe.dev_train_repeat})",
        f"val rows:   {len(val_rows)}",
        f"train hours: {sum(r['duration'] for r in train_rows) / 3600:.2f}",
        f"val hours:   {sum(r['duration'] for r in val_rows) / 3600:.2f}",
        f"train by variety: {train_variety}",
        f"val by variety:   {variety_counts}",
        "",
        f"stats: {stats}",
        "",
        "ORTHOGRAPHY CHECK - mapped training text should look like the dev target:",
        lib.format_fingerprint("tetel (mapped)", tetel_text),
        *[
            lib.format_fingerprint(f"{name} (mapped)",
                                   [r["text"] for r in train_rows if r["source"] == name])
            for name in sorted(recipe.extra_sources)
        ],
        lib.format_fingerprint("val = dev (target)", val_text),
        lib.format_fingerprint("all train text", train_text),
    ]
    text_report = "\n".join(report)
    (out_dir / "diagnostics.txt").write_text(text_report + "\n", encoding="utf-8")
    print("\n" + text_report, flush=True)

    data_vol.commit()
    lib.log(f"[done] derived dataset committed in {lib.elapsed_seconds():.0f}s: {out_dir}")
    return {"recipe_id": recipe_id, "train": len(train_rows), "val": len(val_rows)}


@app.local_entrypoint()
def main(
    ortho_recipe: str = "A",
    dev_train_repeat: int = 3,
    azz_repeat: int = 20,
    nhw_repeat: int = 42,
    balanced: bool = True,
    force: bool = False,
    heldout_azz_speaker: str = "",
    augment_repeats: bool = False,
    crossvar_max_rows: int = 0,
    extra_sources: str = "",
    dev_all_train: bool = False,
    max_train_seconds: float = lib.MAX_TRAIN_SECONDS,
) -> None:
    """--extra-sources "zongolica_asr:16,zacatlan_asr:14": add Amith/Pugh ASR corpora
    (lib.EXTRA_SOURCES), each capped at N hours. Empty (default) = off, recipe ids unchanged.

    --balanced (default) uses the solved per-variety repeat counts (azz=20, nhw=42) that
    match the true test variety mix. Pass --no-balanced to fall back to the old flat
    --dev-train-repeat behaviour (recipe_688b2f91, run 1's severely nhi-skewed recipe).

    --heldout-azz-speaker 9|20: build the DIAGNOSTIC speaker-disjoint azz split instead of
    the normal convo-based one (see pipeline_lib.build_speaker_disjoint_split and
    the project notes - every azz conversation mixes both speakers, so this
    is the only way to measure a genuinely held-out azz speaker's WER). Empty (default) =
    normal behavior, unaffected.

    --augment-repeats: speed-perturb (+/-10%) and pitch-shift (+/-2 semitones) all but the
    first copy of each oversampled azz/nhw dev-train clip, instead of writing byte-identical
    audio for every repeat. Same oversampling ratio, acoustically distinct copies. See
    the project notes for the motivating experiment.

    --crossvar-max-rows N: include up to N rows of nhn/nhq cross-variety Nahuatl
    pretraining data (see MODAL/ingest_omniasr_corpus.py), tagged variety="crossvar".
    0 (default) = disabled.
    """
    per_variety = {"azz": azz_repeat, "nhw": nhw_repeat} if balanced else {}
    heldout = {"azz": heldout_azz_speaker} if heldout_azz_speaker else {}
    recipe = lib.DataRecipe(
        ortho_recipe=ortho_recipe,
        dev_train_repeat=dev_train_repeat,
        dev_train_repeat_per_variety=per_variety,
        heldout_speaker=heldout,
        augment_repeats=augment_repeats,
        crossvar_max_rows=crossvar_max_rows,
        extra_sources=lib.parse_extra_sources(extra_sources),
        dev_all_train=dev_all_train,
        max_train_seconds=max_train_seconds,
    )
    print(f"extra_sources = {recipe.extra_sources or '(none)'}")
    print(f"recipe_id = {recipe.recipe_id}  balanced={balanced}  "
          f"per_variety={per_variety or '(none - using flat dev_train_repeat)'}  "
          f"augment_repeats={augment_repeats}  crossvar_max_rows={crossvar_max_rows}  "
          f"heldout_speaker={heldout or '(none)'}")
    result = prepare.remote(recipe_payload={
        k: v for k, v in recipe.to_dict().items() if k not in ("recipe_id", "versions")
    }, force=force)
    print(f"result: {result}")
