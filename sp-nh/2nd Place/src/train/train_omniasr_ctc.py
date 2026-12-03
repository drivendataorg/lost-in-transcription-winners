"""omniASR CTC (300M/1B/3B v2) fine-tuning with the audited recipe (input layer-norm, no encoder freeze, length-batched steps, checkpoint averaging, leakage guards).

Source: competition code, originally `src/train/train_omniasr_ctc.py`; logic unchanged (comments scrubbed, paths adapted to this archive).

Fine-tune omniASR **CTC** (v1 or v2 cards, 300M-7B) on our Nahuatl recipes.

Rewritten 2026-09-30 after auditing the first version against Meta's own code. The first
version (best 0.4089 reweighted) had four bugs, all fixed here:

  1. **No input normalization.** omniASR models expect every waveform layer-normed to zero mean
     / unit variance (`omnilingual_asr/datasets/utils/audio.py::apply_audio_normalization`, used
     with `normalize_audio=True` by BOTH the inference pipeline and Meta's
     `ctc-finetune-recommendation.yaml`). We fed raw [-1, 1] audio in training and validation.
  2. **Encoder frozen for 50 % of steps.** Meta's CTC-finetune recommendation uses
     `freeze_encoder_for_n_steps: 0` (freezing is for the *from-encoder* recipe, where the CTC
     head is new). We wasted half of every run training only the output projection.
  3. **Validation decoded padded frames** (logits were not cut to `seqs_layout.seq_lens`), and
     UNK marks (U+2047) were scored, so checkpoint selection saw noisy numbers.
  4. **Tiny fixed batches** (8 clips x 4 accum). Meta uses length batching with
     `max_num_elements: 7_680_000` samples (= 480 s of padded audio) per step.

Also new: v2 cards (`omniASR_CTC_{1B,3B}_v2` + `omniASR_tokenizer_written_v2`, needs
omnilingual-asr 0.2.0), a ROUND-TRIP charset check (`decode(encode(c)) == c`; the old check
passed uppercase that actually encoded to UNK), targets passed through the scorer's own
`normalize_text`, a case policy decided by the round trip, leakage assertions (no dev-val id,
audio file or long sentence in train), DataLoader workers, and a full-config run-id hash.

Run:
    modal run src/train/train_omniasr_ctc.py --recipe-id recipe_dc9e93b4 --charset-check-only
    modal run src/train/train_omniasr_ctc.py --recipe-id recipe_dc9e93b4 --max-steps 40 --limit-train 512 --validate-every 20 --validate-after 20
    modal run src/train/train_omniasr_ctc.py --recipe-id recipe_dc9e93b4 --model-card omniASR_CTC_1B_v2
(`main` spawns and returns; follow with `modal app logs <app-id>`.)
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

import pipeline_lib as lib

app = modal.App("nahuatl-train-omniasr-ctc")

data_vol = modal.Volume.from_name(lib.DATA_VOLUME, create_if_missing=True)
ckpt_vol = modal.Volume.from_name(lib.CKPT_VOLUME, create_if_missing=True)

# omnilingual-asr 0.2.0 ships the v2 cards; it needs fairseq2<=0.6 whose fairseq2n pins
# torch 2.8.0. torchaudio pinned with it (a free resolve pulls 2.11 -> libcudart.so.13 error).
image = (
    # 3.11: omnilingual-asr 0.2.0 declares Requires-Python <=3.12, which pip reads as
    # excluding every 3.12.x patch release.
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libsndfile1", "ffmpeg")
    .pip_install(
        "omnilingual-asr==0.2.0",
        "torch==2.8.0",
        "torchaudio==2.8.0",
        "soundfile",
        "librosa",
        "numpy",
        "pandas",
        "jiwer",
    )
    .add_local_python_source("pipeline_lib")
)

FAIRSEQ2_HOME = f"{lib.CKPT_MOUNT}/fairseq2_home"
RUNS_ROOT = f"{lib.CKPT_MOUNT}/omniasr_runs"
UNK_CHAR = "\u2047"
SAMPLE_RATE = 16_000


def default_tokenizer(model_card: str) -> str:
    return "omniASR_tokenizer_written_v2" if model_card.endswith("_v2") else "omniASR_tokenizer_v1"


# ---------------------------------------------------------------------------
# audio / batching helpers (module level so DataLoader workers can pickle them)
# ---------------------------------------------------------------------------
def normalize_waveform(audio):
    """Meta's apply_audio_normalization: layer_norm over the whole clip (eps 1e-5)."""
    import numpy as np

    audio = np.asarray(audio, dtype="float32")
    return (audio - audio.mean()) / np.sqrt(audio.var() + 1e-5)


def _read_int16(path: str):
    import numpy as np

    audio = lib.load_wav16(path)
    return np.clip(np.round(audio * 32767), -32768, 32767).astype("int16")


PACK_ROOT = f"{lib.CKPT_MOUNT}/audio_packs"


def preload_audio(paths: list[str], threads: int = 64, pack_key: str = "",
                  commit=None) -> dict:
    """path -> int16 array. Small-file reads on a Modal volume are latency-bound (a cold
    24k-clip preload ran ~10+ min), so the first run of a recipe writes ONE packed file
    (int16 concat + offsets) to the ckpt volume and later runs read it sequentially."""
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor

    unique = list(dict.fromkeys(paths))
    # every known pack index: recipe packs (PACK_ROOT/<key>/index.json) and source packs
    # written by the clip builders (e.g. /data/openslr92_asr/pack_index.json).
    # entry = [npy_file, start, end] (old recipe packs: [start, end] into <dir>/audio.npy)
    located: dict[str, tuple[str, int, int]] = {}
    index_files = sorted(Path(PACK_ROOT).glob("*/index.json")) if Path(PACK_ROOT).exists() else []
    index_files += [p for p in (Path(lib.DATA_MOUNT) / "openslr92_asr" / "pack_index.json",)
                    if p.exists()]
    for index_file in index_files:
        try:
            index = json.loads(index_file.read_text())
        except Exception:  # noqa: BLE001 - half-written index
            continue
        for path, entry in index.items():
            if len(entry) == 2:
                entry = [str(index_file.parent / "audio.npy"), entry[0], entry[1]]
            located.setdefault(path, tuple(entry))
    cache: dict = {}
    by_file: dict[str, list[str]] = {}
    for p in unique:
        if p in located:
            by_file.setdefault(located[p][0], []).append(p)

    def load_file(item):
        # Whole-file read, NOT mmap: mmap page faults over the volume FUSE mount are
        # latency-bound 4 KB reads (~4 MB/s measured, 12 GB preload would take ~1 h);
        # one sequential np.load of the file runs at full bandwidth.
        npy, members = item
        data = np.load(npy)
        return {p: data[located[p][1]: located[p][2]].copy() for p in members}

    with ThreadPoolExecutor(16) as pool:
        for part in pool.map(load_file, by_file.items()):
            cache.update(part)
    lib.log(f"[audio] {len(cache)}/{len(unique)} clips from {len(by_file)} pack files")
    missing = [p for p in unique if p not in cache]
    with ThreadPoolExecutor(threads) as pool:
        for i, (path, audio) in enumerate(zip(missing, pool.map(_read_int16, missing)), 1):
            cache[path] = audio
            if i % 1000 == 0:
                lib.log(f"[audio] read {i}/{len(missing)} loose files")
    if pack_key and missing:
        pack_dir = Path(PACK_ROOT) / pack_key
        pack_dir.mkdir(parents=True, exist_ok=True)
        index, offset = {}, 0
        npy = str(pack_dir / "audio.npy")
        for p in missing:
            index[p] = [npy, offset, offset + len(cache[p])]
            offset += len(cache[p])
        out = np.lib.format.open_memmap(npy, mode="w+", dtype="int16", shape=(offset,))
        for p in missing:
            _, a, b = index[p]
            out[a:b] = cache[p]
        out.flush()
        del out
        (pack_dir / "index.json").write_text(json.dumps(index))
        if commit:
            commit()
        lib.log(f"[audio] wrote pack {pack_dir} for {len(missing)} clips "
                f"({offset * 2 / 1e9:.2f} GB)")
    return cache


def _make_safe_masker():
    import torch

    class SafeMasker(torch.nn.Module):
        """wav2vec2-style feature masking, computed per row (never raises on short clips).
        Temporal: round(p * len / span) random spans of `span` frames set to a mask
        embedding (initialised to 0; the CTC cards ship none). Channel: round(q * M / cspan)
        random spans of `cspan` model dims zeroed for the whole row."""

        def __init__(self, model_dim, p_time, span, p_chan, cspan):
            super().__init__()
            self.temporal_mask_embed = torch.nn.Parameter(torch.zeros(model_dim))
            self.p_time, self.span, self.p_chan, self.cspan = p_time, span, p_chan, cspan

        def forward(self, seqs, seqs_layout):
            n, s, m = seqs.shape
            lens = seqs_layout.seq_lens
            mask = torch.zeros((n, s), dtype=torch.bool, device=seqs.device)
            for i in range(n):
                length = int(lens[i])
                k = int(round(self.p_time * length / self.span))
                if k <= 0 or length <= self.span:
                    continue
                starts = torch.randint(0, length - self.span, (k,), device=seqs.device)
                idx = (starts[:, None] + torch.arange(self.span, device=seqs.device)).reshape(-1)
                mask[i, idx] = True
            seqs = seqs.clone()
            seqs[mask] = self.temporal_mask_embed.to(seqs.dtype)
            kc = int(round(self.p_chan * m / self.cspan))
            if kc > 0:
                cmask = torch.zeros((n, m), dtype=torch.bool, device=seqs.device)
                for i in range(n):
                    starts = torch.randint(0, m - self.cspan, (kc,), device=seqs.device)
                    idx = (starts[:, None] + torch.arange(self.cspan, device=seqs.device)).reshape(-1)
                    cmask[i, idx] = True
                seqs = seqs.masked_fill(cmask[:, None, :], 0.0)
            return seqs, mask

    return SafeMasker


def SafeMasker(*args):  # noqa: N802 - factory keeps torch import lazy at module level
    return _make_safe_masker()(*args)


def speed_perturb(audio, factor: float):
    """Kaldi-style speed perturbation (tempo + pitch together) by resampling: factor 1.1
    plays 10 % faster -> 1/1.1 as many samples."""
    import numpy as np

    if abs(factor - 1.0) < 1e-3 or len(audio) < 2:
        return audio
    n_out = max(2, int(round(len(audio) / factor)))
    x_old = np.arange(len(audio), dtype=np.float64)
    x_new = np.linspace(0, len(audio) - 1, n_out)
    return np.interp(x_new, x_old, audio).astype("float32")


class MemoryClips:
    """index -> (index, float32 waveform), normalized like Meta's pipeline. With
    `speeds`, each fetch picks a random speed factor (training only)."""

    def __init__(self, paths: list[str], cache: dict, normalize: bool = True,
                 speeds: tuple[float, ...] = (), seed: int = 0) -> None:
        import random

        self.paths, self.cache, self.normalize = paths, cache, normalize
        self.speeds = speeds
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        audio = self.cache[self.paths[index]].astype("float32") / 32767.0
        if self.speeds:
            audio = speed_perturb(audio, self.rng.choice(self.speeds))
        return index, (normalize_waveform(audio) if self.normalize else audio)


def length_batches(durations: list[float], max_batch_seconds: float, seed: int,
                   max_clips: int = 96) -> list[list[int]]:
    """Padding-aware length batching (Meta's BatchingStrategy.LENGTH analogue).

    Sort by duration with a little jitter so batches differ between epochs, cut whenever
    (longest clip x clip count) would exceed the budget, then shuffle the batch order.
    """
    import random

    rng = random.Random(seed)
    order = sorted(range(len(durations)), key=lambda i: durations[i] * rng.uniform(0.95, 1.05))
    batches, current, longest = [], [], 0.0
    for index in order:
        duration = durations[index]
        new_longest = max(longest, duration)
        if current and (new_longest * (len(current) + 1) > max_batch_seconds
                        or len(current) >= max_clips):
            batches.append(current)
            current, new_longest = [], duration
        current.append(index)
        longest = new_longest
    if current:
        batches.append(current)
    rng.shuffle(batches)
    return batches


# ---------------------------------------------------------------------------
# tokenizer helpers
# ---------------------------------------------------------------------------
def load_tokenizer_named(name: str):
    from fairseq2.data.tokenizers.hub import load_tokenizer

    tried = []
    for candidate in dict.fromkeys([name, name.replace("_v1", ""), "omniASR_tokenizer"]):
        try:
            tokenizer = load_tokenizer(candidate)
            lib.log(f"[tokenizer] loaded {candidate!r}")
            return tokenizer, candidate
        except Exception as exc:  # noqa: BLE001
            tried.append(f"{candidate} ({type(exc).__name__}: {exc})")
    raise RuntimeError(f"no usable tokenizer; tried: {tried}")


def round_trip_report(texts: list[str], encoder, decoder, unk_idx) -> dict:
    """Which characters survive decode(encode(c)) == c WITHOUT producing UNK."""
    from collections import Counter

    counts = Counter()
    for text in texts:
        counts.update(text)
    ok, bad = [], {}
    for ch, n in counts.items():
        if ch == " ":
            continue
        try:
            ids = encoder(ch)
            has_unk = unk_idx is not None and bool((ids == unk_idx).any())
            back = decoder(ids)
            back = back if isinstance(back, str) else str(back)
            if has_unk or back.strip() != ch:
                bad[ch] = n
            else:
                ok.append(ch)
        except Exception:  # noqa: BLE001
            bad[ch] = n
    upper_bad = sorted(c for c in bad if c.isupper())
    return {"ok": sorted(ok), "bad": dict(sorted(bad.items(), key=lambda kv: -kv[1])),
            "uppercase_unreachable": upper_bad, "distinct": len(counts)}


def make_target_text(text: str, lowercase: bool, bad_chars: set[str]) -> str:
    """Training target = exactly what score.py compares (+ case policy, - unencodable)."""
    import re

    target = lib.normalize_text(lib.clean_text(text))
    if lowercase:
        target = target.lower()
    if bad_chars:
        target = "".join(ch for ch in target if ch not in bad_chars)
    return re.sub(r"\s+", " ", target).strip()


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------
def _train_body(
    recipe_id: str = "recipe_dc9e93b4",
    model_card: str = "omniASR_CTC_1B_v2",
    tokenizer_name: str = "",
    lr: float = 1e-5,
    max_steps: int = 5000,
    max_batch_seconds: float = 480.0,
    grad_accum: int = 1,
    freeze_encoder_steps: int = 0,
    validate_every: int = 500,
    validate_after: int = 500,
    limit_train: int = 0,
    limit_val: int = 0,
    seed: int = 20260930,
    charset_check_only: bool = False,
    case_policy: str = "auto",
    normalize_audio: bool = True,
    max_grad_norm: float = 5.0,
    preload_threads: int = 64,
    tag: str = "",
    source_hours: str = "",
    freeze_feature_extractor: bool = True,
    validate_at_start: bool = False,
    grad_checkpoint: bool = False,
    avg_start_ratio: float = 0.5,
    init_from: str = "",
    mask_time_prob: float = 0.0,
    mask_channel_prob: float = 0.0,
    speed_factors: str = "",
    final_mode: bool = False,
) -> dict:
    """source_hours: optional "source:hours,..." cap applied to train rows by `source` (used for
    ablations without rebuilding a recipe)."""
    import os
    import random
    import re
    from collections import Counter

    Path(FAIRSEQ2_HOME).mkdir(parents=True, exist_ok=True)
    os.environ["HOME"] = FAIRSEQ2_HOME
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import numpy as np
    import torch
    from fairseq2.models.hub import load_model
    from fairseq2.nn import BatchLayout

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    lib.log(f"[env] torch {torch.__version__} cuda={torch.cuda.is_available()} "
            f"gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-'}")

    config = {k: v for k, v in locals().items()
              if k in ("recipe_id", "model_card", "tokenizer_name", "lr", "max_steps",
                       "max_batch_seconds", "grad_accum", "freeze_encoder_steps", "seed",
                       "case_policy", "normalize_audio", "max_grad_norm", "limit_train",
                       "tag", "source_hours", "freeze_feature_extractor", "grad_checkpoint", "avg_start_ratio", "init_from",
                       "mask_time_prob", "mask_channel_prob", "speed_factors", "final_mode")}
    tokenizer_name = tokenizer_name or default_tokenizer(model_card)
    config["tokenizer_name"] = tokenizer_name

    derived = Path(lib.DERIVED_ROOT) / recipe_id
    train_rows = lib.read_jsonl(derived / "train.jsonl")
    val_rows = lib.read_jsonl(derived / "val.jsonl")

    if source_hours:
        caps = {k: float(v) for k, v in (p.split(":") for p in source_hours.split(",") if p)}
        rng_cap = random.Random(seed)
        rng_cap.shuffle(train_rows)
        used: Counter = Counter()
        kept = []
        for row in train_rows:
            src = row.get("source", "?")
            if src in caps:
                if used[src] + row["duration"] > caps[src] * 3600:
                    continue
                used[src] += row["duration"]
            kept.append(row)
        lib.log(f"[data] source caps {caps}: kept {len(kept)}/{len(train_rows)}")
        train_rows = kept
    if limit_train:
        random.Random(seed).shuffle(train_rows)
        train_rows = train_rows[:limit_train]
    if limit_val:
        val_rows = val_rows[:limit_val]

    # ---- LEAKAGE GUARDS: dev-val must never reach training in any form
    val_ids = {r["id"] for r in val_rows}
    val_audio = {Path(r["audio"]).name for r in val_rows}
    leaked_ids = [r["id"] for r in train_rows if r["id"] in val_ids]
    leaked_audio = [r["audio"] for r in train_rows if Path(r["audio"]).name in val_audio
                    and r.get("source") == "dev"]
    if (leaked_ids or leaked_audio) and final_mode:
        lib.log(f"[leak] FINAL MODE: {len(leaked_ids)} val clips are in train on purpose "
                "(all-dev final model) -> val numbers below are NOT a held-out estimate")
    elif leaked_ids or leaked_audio:
        raise RuntimeError(f"LEAKAGE: {len(leaked_ids)} val ids / {len(leaked_audio)} val "
                           f"audio files in train, e.g. {(leaked_ids + leaked_audio)[:3]}")
    val_sentences = {lib.normalize_text(r["text"]).lower() for r in val_rows
                     if len(r["text"].split()) >= 5}
    text_hits = Counter(r.get("source", "?") for r in train_rows
                        if lib.normalize_text(r["text"]).lower() in val_sentences)
    lib.log(f"[leak] 0 val ids / 0 val audio in train. Train rows whose full text equals a "
            f">=5-word val sentence: {dict(text_hits) or 0}")

    lib.log(f"[data] recipe={recipe_id} train={len(train_rows)} "
            f"({sum(r['duration'] for r in train_rows) / 3600:.2f} h) val={len(val_rows)}")
    lib.log(f"[data] train by variety: {dict(Counter(r.get('variety', '?') for r in train_rows))}")
    lib.log(f"[data] train by source : {dict(Counter(r.get('source', '?') for r in train_rows))}")

    # ---- tokenizer + round-trip charset
    tokenizer, tokenizer_name = load_tokenizer_named(tokenizer_name)
    config["tokenizer_name"] = tokenizer_name
    encoder = tokenizer.create_raw_encoder() if hasattr(tokenizer, "create_raw_encoder") \
        else tokenizer.create_encoder()
    decoder = tokenizer.create_decoder()
    vocab_info = tokenizer.vocab_info
    unk_idx = getattr(vocab_info, "unk_idx", None)
    skip_ids = {0} | {i for i in (getattr(vocab_info, "pad_idx", None),
                                  getattr(vocab_info, "eos_idx", None),
                                  getattr(vocab_info, "bos_idx", None), unk_idx)
                      if i is not None}
    lib.log(f"[tokenizer] vocab={vocab_info.size} unk={unk_idx} skip_ids={sorted(skip_ids)}")
    probe = encoder("kuali Nochi")
    lib.log(f"[tokenizer] raw encode('kuali Nochi') -> {probe.tolist()} -> {decoder(probe)!r}; "
            f"default encoder -> {tokenizer.create_encoder()('kuali Nochi').tolist()}")

    scored_train = [lib.normalize_text(lib.clean_text(r["text"])) for r in train_rows]
    report = round_trip_report(scored_train, encoder, decoder, unk_idx)
    lib.log(f"[charset] {report['distinct']} distinct chars; NOT round-trippable "
            f"(char: count) {report['bad']}")
    if case_policy == "auto":
        lowercase = bool(report["uppercase_unreachable"])
    else:
        lowercase = case_policy == "lower"
    lib.log(f"[charset] uppercase unreachable: {report['uppercase_unreachable'][:30]} -> "
            f"lowercase targets = {lowercase} (policy {case_policy})")
    bad_chars = {c for c in report["bad"] if not (lowercase and c.isupper())}
    config["lowercase_targets"] = lowercase
    if charset_check_only:
        return {"charset": report, "lowercase": lowercase, "tokenizer": tokenizer_name}

    # ---- targets (pre-encoded once) + Meta's fast-speech filter
    targets: list[list[int]] = []
    kept_rows, dropped = [], Counter()
    for row in train_rows:
        text = make_target_text(row["text"], lowercase, bad_chars)
        if not text:
            dropped["empty"] += 1
            continue
        ids = [int(t) for t in encoder(text).tolist() if int(t) != unk_idx]
        if row["duration"] * SAMPLE_RATE / max(1, len(ids)) < 160:  # min_samples_per_char
            dropped["fast_speech"] += 1
            continue
        kept_rows.append(row)
        targets.append(ids)
    train_rows = kept_rows
    lib.log(f"[targets] kept {len(train_rows)} rows, dropped {dict(dropped)}; sample: "
            f"{make_target_text(train_rows[0]['text'], lowercase, bad_chars)!r}")

    # ---- model
    lib.log(f"[model] loading {model_card}")
    model = load_model(model_card, dtype=torch.float32, device=torch.device("cuda"))
    if init_from:
        # two-stage training: continue from a finished run's checkpoint ("<run_id>/avg.pt"
        # or "<run_id>" -> best.pt), e.g. broad data first, then in-domain adaptation.
        init_path = Path(RUNS_ROOT) / init_from
        if init_path.is_dir():
            init_path = init_path / "best.pt"
        model.load_state_dict(torch.load(init_path, map_location="cuda"))
        lib.log(f"[model] initialised from {init_path}")
    if mask_time_prob > 0:
        # SpecAugment-style feature masking, the standard wav2vec2 fine-tuning regularizer
        # (fairseq w2v2 fine-tune configs: temporal spans of 10 frames + channel spans of
        # 64). The released CTC cards ship masker=None. fairseq2's own masker is used, so
        # the model's forward applies it only in training mode (`self.masker if
        # self.training`). The mask embedding starts at 0 (the checkpoint has none) and is
        # NOT saved: checkpoints stay loadable by a masker-free model / the HF export.
        # Own per-row masker instead of fairseq2's StandardWav2Vec2Masker: that one forces the
        # same span count on every row (set by the shortest) and raises ValueError when a
        # short clip allows fewer than min_num_spans (crashed E5/E6 at step ~50).
        model.masker = SafeMasker(model.model_dim, mask_time_prob, 10, mask_channel_prob, 64).cuda()
        lib.log(f"[augment] feature masking: time p={mask_time_prob} span 10, "
                f"channel p={mask_channel_prob} span 64")
    model.train()

    def export_state() -> dict:
        return {k: v for k, v in model.state_dict().items() if not k.startswith("masker.")}
    lib.log(f"[model] {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M params; "
            f"masker={getattr(model, 'masker', None)!r}"[:600])
    proj = model.final_proj  # fairseq2 Linear: output_dim (torch Linear: out_features)
    out_width = int(getattr(proj, "output_dim", None) or getattr(proj, "out_features", 0)
                    or proj.weight.shape[0])
    if out_width != vocab_info.size:
        raise RuntimeError(f"vocab mismatch: tokenizer {vocab_info.size} vs model {out_width}")

    encoder_modules = [model.encoder_frontend, model.encoder]
    feature_extractor = getattr(model.encoder_frontend, "feature_extractor", None)

    def set_encoder_trainable(flag: bool) -> None:
        for module in encoder_modules:
            for param in module.parameters():
                param.requires_grad = flag
        # The conv waveform feature extractor stays frozen (standard wav2vec2 fine-tuning,
        # fairseq's feature_grad_mult=0): no gain on small data, and skipping its backward
        # saves the largest activations in the network.
        if freeze_feature_extractor and feature_extractor is not None:
            for param in feature_extractor.parameters():
                param.requires_grad = False

    set_encoder_trainable(freeze_encoder_steps <= 0)
    if grad_checkpoint:
        # Activation checkpointing per transformer layer. Both round-2 OOMs (1B at step
        # ~350 on recipe_51b4b431, 3B at step 1 on an H200) come from attention/FFN
        # activations of long padded batches; recomputing them in backward trades ~30 %
        # speed for memory. Non-reentrant checkpoint handles kwargs and keeps RNG state.
        from torch.utils.checkpoint import checkpoint

        def wrap(layer):
            original = layer.forward

            def forward(*args, **kwargs):
                if layer.training and torch.is_grad_enabled():
                    return checkpoint(original, *args, use_reentrant=False, **kwargs)
                return original(*args, **kwargs)

            layer.forward = forward

        for layer in model.encoder.layers:
            wrap(layer)
        lib.log(f"[model] activation checkpointing on {len(model.encoder.layers)} layers")
    lib.log(f"[model] trainable params: "
            f"{sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.0f}M "
            f"(feature extractor frozen={freeze_feature_extractor and feature_extractor is not None})")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.98), eps=1e-8,
                                  weight_decay=0.0)

    def lr_at(step: int) -> float:  # tri-stage 10/40/50, scales 0.01 -> 1 -> 0.05
        warmup, hold = 0.1 * max_steps, 0.5 * max_steps
        if step < warmup:
            return lr * (0.01 + 0.99 * step / max(1, warmup))
        if step < hold:
            return lr
        return lr * (1 - 0.95 * (step - hold) / max(1, max_steps - hold))

    run_id = lib.make_run_id(config)
    run_dir = Path(RUNS_ROOT) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    lib.write_json(run_dir / "config.json", {**config, "run_id": run_id,
                                             "charset": report, "dropped": dict(dropped),
                                             "train_rows": len(train_rows)})
    lib.log(f"[run] {run_id} -> {run_dir}  config={config}")

    def to_batch(items, row_targets=None):
        audios = [a for _, a in items]
        lens = [len(a) for a in audios]
        source = torch.zeros(len(audios), max(lens), dtype=torch.float32)
        for i, audio in enumerate(audios):
            source[i, : len(audio)] = torch.from_numpy(audio)  # normalized in the worker
        source_layout = BatchLayout.of(source, seq_lens=lens)
        if row_targets is None:
            return source.cuda(non_blocking=True), source_layout
        t_lens = [len(t) for t in row_targets]
        target = torch.zeros(len(row_targets), max(t_lens), dtype=torch.int64)
        for i, ids in enumerate(row_targets):
            target[i, : len(ids)] = torch.tensor(ids, dtype=torch.int64)
        target_layout = BatchLayout.of(target, seq_lens=t_lens)
        return (source.cuda(non_blocking=True), source_layout, target.cuda(non_blocking=True),
                target_layout, sum(t_lens))

    # Preload ALL audio into RAM as int16 with many threads. Cold Modal-volume reads are
    # latency-bound (~6-7 files/s single-threaded, measured earlier): the shakeout spent
    # ~3 s/step waiting on FLAC reads. 42 h of int16 audio = ~4.8 GB.
    train_paths = [r["audio"] for r in train_rows]
    val_paths = [r["audio"] for r in val_rows]
    t_load = lib.elapsed_seconds()
    cache = preload_audio(train_paths + val_paths, threads=preload_threads,
                          pack_key=recipe_id if not limit_train else "",
                          commit=ckpt_vol.commit)
    lib.log(f"[audio] preloaded {len(cache)} clips "
            f"({sum(a.nbytes for a in cache.values()) / 1e9:.2f} GB int16) in "
            f"{lib.elapsed_seconds() - t_load:.0f}s")
    speeds = tuple(float(s) for s in speed_factors.split(",") if s) if speed_factors else ()
    dataset = MemoryClips(train_paths, cache, normalize_audio, speeds=speeds, seed=seed)
    if speeds:
        lib.log(f"[augment] speed perturbation factors {speeds} (random per clip per epoch)")
    durations = [float(r["duration"]) for r in train_rows]

    def greedy_decode(logits, n_frames: int) -> str:
        ids = logits[:n_frames].argmax(-1).tolist()
        collapsed, previous = [], None
        for token_id in ids:
            if token_id != previous and token_id not in skip_ids:
                collapsed.append(token_id)
            previous = token_id
        if not collapsed:
            return ""
        text = decoder(torch.tensor(collapsed, dtype=torch.int64))
        text = text if isinstance(text, str) else str(text)
        return re.sub(r"\s+", " ", text.replace(UNK_CHAR, " ")).strip()

    val_dataset = MemoryClips(val_paths, cache, normalize_audio)
    val_batches = length_batches([float(r["duration"]) for r in val_rows], 400.0, seed=0)

    @torch.no_grad()
    def validate(step: int) -> dict:
        model.eval()
        hypotheses = [""] * len(val_rows)
        for batch_indices in val_batches:
            items = [val_dataset[i] for i in batch_indices]
            source, layout = to_batch(items)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, out_layout = model(source, layout)
            logits = logits.float().cpu()
            for j, index in enumerate(batch_indices):
                hypotheses[index] = greedy_decode(logits[j], int(out_layout.seq_lens[j]))
        model.train()
        breakdown = lib.wer_breakdown(val_rows, hypotheses)
        breakdown["reweighted"] = lib.reweighted_wer(breakdown)
        breakdown["step"] = step
        lib.log(f"[val step {step}] " + lib.format_breakdown(breakdown).strip())
        lib.log(f"[val step {step}] reweighted = {breakdown['reweighted']['reweighted_wer']:.4f}")
        import pandas as pd

        pd.DataFrame({"id": [r["id"] for r in val_rows],
                      "variety": [r.get("variety", "") for r in val_rows],
                      "reference": [r["text"] for r in val_rows],
                      "hypothesis": hypotheses}).to_csv(
            run_dir / f"eval_predictions_{step}.csv", index=False)
        return breakdown

    def batch_stream():
        epoch = 0
        while True:
            batches = length_batches(durations, max_batch_seconds, seed=seed + epoch)
            lib.log(f"[data] epoch {epoch}: {len(batches)} batches")
            for batch_indices in batches:
                yield [dataset[i] for i in batch_indices]
            epoch += 1

    stream = batch_stream()
    best = {"reweighted": 9.9, "step": -1}
    avg_sum: dict = {}
    avg_count = [0]
    if validate_at_start:
        base = validate(0)
        lib.append_jsonl(run_dir / "metrics.jsonl",
                         {"step": 0, "val_reweighted": base["reweighted"]["reweighted_wer"],
                          "val_raw": base["overall"],
                          "by_variety": {k: v["wer"] for k, v in base["by_variety"].items()}})
    start = lib.elapsed_seconds()
    step, frozen = 0, freeze_encoder_steps > 0
    if frozen:
        lib.log(f"[freeze] encoder frozen for {freeze_encoder_steps} steps")
    audio_seconds = 0.0

    while step < max_steps:
        if frozen and step >= freeze_encoder_steps:
            set_encoder_trainable(True)
            frozen = False
            lib.log(f"[freeze] encoder unfrozen at step {step}")
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step)
        optimizer.zero_grad(set_to_none=True)
        micro = []
        for _ in range(grad_accum):
            items = next(stream)
            micro.append(items)
        total_tokens = sum(len(targets[i]) for items in micro for i, _ in items)
        step_loss = 0.0
        for items in micro:
            row_targets = [targets[i] for i, _ in items]
            source, layout, target, target_layout, _ = to_batch(items, row_targets)
            audio_seconds += sum(durations[i] for i, _ in items)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(source, layout, target, target_layout)
            (loss / total_tokens).backward()
            step_loss += float(loss.detach()) / total_tokens
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        step += 1

        if step % 25 == 0 or step == 1:
            elapsed = lib.elapsed_seconds() - start
            lib.log(f"[train] step {step}/{max_steps} loss/tok {step_loss:.4f} "
                    f"gnorm {float(grad_norm):.2f} lr {lr_at(step):.2e} "
                    f"audio {audio_seconds / 3600:.2f} h seen "
                    f"{lib.format_eta(step, max_steps, elapsed)}")
            lib.append_jsonl(run_dir / "metrics.jsonl",
                             {"step": step, "loss_per_token": step_loss,
                              "grad_norm": float(grad_norm), "lr": lr_at(step),
                              "audio_hours": audio_seconds / 3600})

        if step >= validate_after and (step % validate_every == 0 or step == max_steps):
            breakdown = validate(step)
            score = breakdown["reweighted"]["reweighted_wer"]
            lib.append_jsonl(run_dir / "metrics.jsonl",
                             {"step": step, "val_reweighted": score,
                              "val_raw": breakdown["overall"],
                              "by_variety": {k: v["wer"] for k, v in
                                             breakdown["by_variety"].items()}})
            if score < best["reweighted"]:
                best = {"reweighted": score, "step": step}
                torch.save(export_state(), run_dir / "best.pt")
                lib.write_json(run_dir / "best_report.json", breakdown)
                lib.log(f"[val] NEW BEST reweighted {score:.4f} at step {step} -> best.pt")
            # Checkpoint averaging: E1's curve was flat-and-noisy (0.40-0.43) from step 500
            # on, the regime where averaging the late checkpoints usually beats any single
            # one. Keep a running fp32 CPU sum of weights at every validation from
            # avg_start_ratio * max_steps onwards.
            if avg_start_ratio < 1.0 and step >= avg_start_ratio * max_steps:
                with torch.no_grad():
                    for name, tensor in export_state().items():
                        if not tensor.is_floating_point():
                            continue
                        cpu = tensor.detach().float().cpu()
                        if name in avg_sum:
                            avg_sum[name] += cpu
                        else:
                            avg_sum[name] = cpu.clone()
                avg_count[0] += 1
                lib.log(f"[avg] added step {step} ({avg_count[0]} checkpoints in average)")
            ckpt_vol.commit()

    avg_result = None
    if avg_count[0] >= 2:
        with torch.no_grad():
            current = model.state_dict()
            averaged = {k: (avg_sum[k] / avg_count[0]).to(v.dtype) if k in avg_sum else v
                        for k, v in current.items()}
            model.load_state_dict(averaged)
            model.masker = None  # validate/save the averaged model exactly as deployed
        breakdown = validate(step + 1)  # predictions file eval_predictions_<steps+1>.csv = avg
        avg_score = breakdown["reweighted"]["reweighted_wer"]
        torch.save(export_state(), run_dir / "avg.pt")
        lib.write_json(run_dir / "avg_report.json", breakdown)
        avg_result = {"reweighted": avg_score, "n": avg_count[0]}
        lib.log(f"[avg] averaged {avg_count[0]} checkpoints -> reweighted {avg_score:.4f} "
                f"(best single {best['reweighted']:.4f}) -> avg.pt")

    summary = {"run_id": run_id, "best_reweighted": best["reweighted"],
               "best_step": best["step"], "steps": step, "config": config,
               "average": avg_result}
    lib.write_json(run_dir / "summary.json", summary)
    ckpt_vol.commit()
    lib.log(f"[done] {json.dumps(summary)}")
    return summary


_TRAIN_KW = dict(
    image=image, cpu=16.0, memory=131072,
    volumes={lib.DATA_MOUNT: data_vol.read_only(), lib.CKPT_MOUNT: ckpt_vol},
    timeout=60 * 60 * 20,
)


# modal 1.2.4 has no Function.with_options -> one decorated wrapper per GPU type
@app.function(gpu="H100", **_TRAIN_KW)
def train(kwargs: dict) -> dict:
    return _train_body(**kwargs)


@app.function(gpu="H200", **_TRAIN_KW)
def train_h200(kwargs: dict) -> dict:
    return _train_body(**kwargs)


# ---------------------------------------------------------------------------
# distributed audio packing: per-file reads on a Modal volume are latency-bound (a single
# container managed only a few files/s while another job hammered the volume), so fan the
# reads out over many containers, each writing one pack the trainer can mmap.
# ---------------------------------------------------------------------------
pack_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libsndfile1")
    .pip_install("numpy", "soundfile", "librosa")
    .add_local_python_source("pipeline_lib")
)


@app.function(image=pack_image, cpu=4.0, memory=16384, timeout=60 * 60,
              volumes={lib.DATA_MOUNT: data_vol.read_only(), lib.CKPT_MOUNT: ckpt_vol})
def pack_chunk(key: str, paths: list[str]) -> dict:
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor

    pack_dir = Path(PACK_ROOT) / key
    if (pack_dir / "index.json").exists():
        return {"key": key, "skipped": True}
    t0 = lib.elapsed_seconds()
    with ThreadPoolExecutor(32) as pool:
        audios = list(pool.map(_read_int16, paths))
    pack_dir.mkdir(parents=True, exist_ok=True)
    npy = str(pack_dir / "audio.npy")
    index, offset = {}, 0
    for p, a in zip(paths, audios):
        index[p] = [npy, offset, offset + len(a)]
        offset += len(a)
    np.save(npy, np.concatenate(audios) if audios else np.zeros(0, "int16"))
    (pack_dir / "index.json").write_text(json.dumps(index))
    ckpt_vol.commit()
    return {"key": key, "files": len(paths), "seconds": round(lib.elapsed_seconds() - t0, 1),
            "mb": round(offset * 2 / 1e6, 1)}


@app.function(image=pack_image, cpu=2.0, memory=8192, timeout=60 * 90,
              volumes={lib.DATA_MOUNT: data_vol.read_only(), lib.CKPT_MOUNT: ckpt_vol})
def pack_recipe(recipe_id: str, chunk: int = 800) -> dict:
    """Pack every train/val clip of a recipe not already inside some pack."""
    import hashlib

    derived = Path(lib.DERIVED_ROOT) / recipe_id
    rows = lib.read_jsonl(derived / "train.jsonl") + lib.read_jsonl(derived / "val.jsonl")
    paths = list(dict.fromkeys(r["audio"] for r in rows))
    known: set[str] = set()
    for index_file in list(Path(PACK_ROOT).glob("*/index.json")) + [
            Path(lib.DATA_MOUNT) / "openslr92_asr" / "pack_index.json"]:
        if index_file.exists():
            try:
                known.update(json.loads(index_file.read_text()))
            except Exception:  # noqa: BLE001
                pass
    todo = sorted(p for p in paths if p not in known)
    chunks = [todo[i: i + chunk] for i in range(0, len(todo), chunk)]
    lib.log(f"[pack] {recipe_id}: {len(paths)} clips, {len(todo)} not yet packed -> "
            f"{len(chunks)} chunks")
    keys = ["src_" + hashlib.sha1("\n".join(c).encode()).hexdigest()[:12] for c in chunks]
    results = list(pack_chunk.starmap(zip(keys, chunks)))
    total = sum(r.get("files", 0) for r in results)
    lib.log(f"[pack] done: {total} files packed; slowest chunk "
            f"{max((r.get('seconds', 0) for r in results), default=0)} s")
    return {"clips": len(paths), "packed_now": total, "chunks": len(chunks)}


@app.local_entrypoint()
def pack(recipe_id: str) -> None:
    print(pack_recipe.remote(recipe_id=recipe_id))


@app.local_entrypoint()
def main(
    recipe_id: str = "recipe_dc9e93b4",
    model_card: str = "omniASR_CTC_1B_v2",
    tokenizer_name: str = "",
    lr: float = 1e-5,
    max_steps: int = 5000,
    max_batch_seconds: float = 480.0,
    grad_accum: int = 1,
    freeze_encoder_steps: int = 0,
    validate_every: int = 500,
    validate_after: int = 500,
    limit_train: int = 0,
    limit_val: int = 0,
    charset_check_only: bool = False,
    case_policy: str = "auto",
    normalize_audio: bool = True,
    gpu: str = "H100",
    tag: str = "",
    source_hours: str = "",
    validate_at_start: bool = False,
    grad_checkpoint: bool = False,
    avg_start_ratio: float = 0.5,
    init_from: str = "",
    mask_time_prob: float = 0.0,
    mask_channel_prob: float = 0.0,
    speed_factors: str = "",
    final_mode: bool = False,
    wait: bool = False,
) -> None:
    kwargs = dict(
        recipe_id=recipe_id, model_card=model_card, tokenizer_name=tokenizer_name, lr=lr,
        max_steps=max_steps, max_batch_seconds=max_batch_seconds, grad_accum=grad_accum,
        freeze_encoder_steps=freeze_encoder_steps, validate_every=validate_every,
        validate_after=validate_after, limit_train=limit_train, limit_val=limit_val,
        charset_check_only=charset_check_only, case_policy=case_policy,
        normalize_audio=normalize_audio, tag=tag, source_hours=source_hours,
        validate_at_start=validate_at_start, grad_checkpoint=grad_checkpoint,
        avg_start_ratio=avg_start_ratio, init_from=init_from,
        mask_time_prob=mask_time_prob, mask_channel_prob=mask_channel_prob,
        speed_factors=speed_factors, final_mode=final_mode,
    )
    fn = {"H100": train, "H200": train_h200}[gpu]
    if wait or charset_check_only:
        print(json.dumps(fn.remote(kwargs), indent=2, default=str)[:4000])
        return
    call = fn.spawn(kwargs)
    print(f"spawned train call {call.object_id}  ({model_card}, {recipe_id}, tag={tag!r})")
