"""Reusable CTC fine-tuning pieces: labels, base-model loading, dataset, augmentation,
duration-bucketed weighted batch sampling and collation.

Used by ``scripts/train_ctc.py``; everything here is picklable (Windows ``spawn``
DataLoader workers) and needs only numpy / scipy / torch / transformers / soundfile.
"""

from __future__ import annotations

import json
import math
import warnings
from collections import Counter
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .audio import TARGET_SR, load_audio
from .decoding import input_key, preprocess

BLANK = ""
SPACE = " "
SPM_SPACE = "▁"

# --------------------------------------------------------------------------------------
# labels
# --------------------------------------------------------------------------------------


def text_chars(texts: Sequence[str], min_count: int = 1) -> list[str]:
    c = Counter()
    for t in texts:
        c.update(ch for ch in " ".join((t or "").split()) if ch != SPACE)
    return sorted(ch for ch, n in c.items() if n >= min_count)


def _read_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def _base_file(base: str | Path, name: str) -> Path | None:
    """``base/name`` for a local dir, else try the HF hub cache/download (None if absent)."""
    d = Path(base)
    if d.is_dir():
        return d / name if (d / name).exists() else None
    try:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(str(base), name))
    except Exception:
        return None


def base_vocab(base_model_dir: str | Path | None, target_lang: str | None = None) -> tuple[dict[str, int], int] | None:
    """``(label -> old head row, old blank row)`` for a base model, or None (fresh head).

    ``base_model_dir`` is a local dir or a hub id.

    * converted omniASR (``omniasr_tokenizer.json``): pieces, ``"▁"`` -> ``" "``, blank = ``blank_id``.
      Only ``normal``-type pieces map to characters.
    * HF ``vocab.json`` (MMS / Wav2Vec2CTCTokenizer; nested per-language dicts use
      ``target_lang``): ``"|"`` (or the configured word delimiter) -> ``" "``, blank = pad token.
    """
    if base_model_dir is None:
        return None
    lit = _base_file(base_model_dir, "lit_vocab.json")  # our own fine-tuned model dir (stage-2 training)
    if lit is not None:
        lv = _read_json(lit)
        return {c: i for i, c in enumerate(lv["labels"]) if i != int(lv.get("blank_id", 0))}, int(lv.get("blank_id", 0))
    omni = _base_file(base_model_dir, "omniasr_tokenizer.json")
    if omni is not None:
        meta = _read_json(omni)
        m: dict[str, int] = {}
        for i, (p, t) in enumerate(zip(meta["pieces"], meta["types"])):
            if t != "normal":
                continue
            key = SPACE if p == SPM_SPACE else p
            if len(key) == 1 and key not in m:
                m[key] = i
        blank = int(meta.get("blank_id", 0))
        if meta["types"][blank] not in ("control", "unused"):
            warnings.warn(f"omniasr_tokenizer.json: blank id {blank} has type {meta['types'][blank]!r}, expected 'control'")
        return m, blank
    vf = _base_file(base_model_dir, "vocab.json")
    if vf is not None:
        vocab = _read_json(vf)
        if vocab and all(isinstance(v, dict) for v in vocab.values()):
            if target_lang is None or target_lang not in vocab:
                raise ValueError(f"{vf} is per-language; set target_lang to one of {sorted(vocab)[:10]}...")
            vocab = vocab[target_lang]
        tcf = _base_file(base_model_dir, "tokenizer_config.json")
        tc = _read_json(tcf) if tcf is not None else {}
        delim = tc.get("word_delimiter_token", "|") or "|"
        pad = tc.get("pad_token", "<pad>")
        if isinstance(pad, dict):
            pad = pad.get("content", "<pad>")
        m = {}
        for tok, i in vocab.items():
            key = SPACE if tok in (delim, SPM_SPACE) else tok
            if len(key) == 1 and key not in m:
                m[key] = int(i)
        blank = int(vocab.get(pad, 0))
        return m, blank
    return None


def build_labels(texts: Sequence[str], base_model_dir: str | Path | None = None, *, min_char_count: int = 1,
                 extra_chars: str = "", target_lang: str | None = None) -> tuple[list[str], list[int | None] | None]:
    """Labels per the model-dir contract: ``["", " ", *sorted chars]``.

    Returns ``(labels, keep_rows)``. ``keep_rows[i]`` is the pretrained ``lm_head`` row to copy
    for ``labels[i]`` (None -> fresh row); ``keep_rows`` is None when the base has no usable
    vocabulary (plain / SSL model -> fresh head).
    """
    chars = sorted((set(text_chars(texts, min_char_count)) | set(extra_chars)) - {SPACE, BLANK})
    labels = [BLANK, SPACE] + chars
    bv = base_vocab(base_model_dir, target_lang)
    if bv is None:
        return labels, None
    m, blank = bv
    keep = [blank] + [m.get(c) for c in labels[1:]]
    return labels, keep


# --------------------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------------------

_CONFIG_OVERRIDE_KEYS = {
    "mask_time_prob", "mask_time_length", "mask_time_min_masks", "mask_feature_prob", "mask_feature_length",
    "mask_feature_min_masks", "layerdrop", "hidden_dropout", "attention_dropout", "activation_dropout",
    "feat_proj_dropout", "final_dropout", "apply_spec_augment", "add_adapter", "num_adapter_layers",
    "adapter_stride", "adapter_kernel_size", "conformer_conv_dropout", "position_embeddings_type",
}


def load_base_model(base: str, labels: list[str], keep_rows: list[int | None] | None = None,
                    overrides: dict | None = None, *, gradient_checkpointing: bool = False,
                    freeze_feature_encoder: bool = True, target_lang: str | None = None,
                    new_row_std: float = 0.02, verbose: bool = True):
    """Load ``base`` (local dir or hub id) as a CTC model with an ``lm_head`` sized to ``labels``.

    Pretrained head rows listed in ``keep_rows`` are copied; other rows are fresh
    (normal(0, ``new_row_std``), bias 0). Sets ``vocab_size``, ``pad_token_id=0`` (blank),
    ``ctc_loss_reduction="mean"``, ``ctc_zero_infinity=True`` and the SpecAugment /
    dropout / layerdrop ``overrides``.
    """
    import torch
    from transformers import AutoConfig, AutoModelForCTC

    overrides = dict(overrides or {})
    unknown = set(overrides) - _CONFIG_OVERRIDE_KEYS
    if unknown:
        raise ValueError(f"unsupported model overrides: {sorted(unknown)}")
    if overrides.get("mask_time_prob", 0) > 0 or overrides.get("mask_feature_prob", 0) > 0:
        overrides.setdefault("apply_spec_augment", True)
    cfg = AutoConfig.from_pretrained(base)
    kw: dict[str, Any] = dict(overrides)
    if getattr(cfg, "vocab_size", None) is None:
        kw["vocab_size"] = len(labels)
    if target_lang:
        kw.update(target_lang=target_lang, ignore_mismatched_sizes=True)
    model, info = AutoModelForCTC.from_pretrained(base, output_loading_info=True, **kw)
    missing = set(info.get("missing_keys", []))
    head_is_pretrained = not any(k.startswith("lm_head") for k in missing)
    for name, p in model.named_parameters():
        if name.endswith("masked_spec_embed") and any(k.endswith("masked_spec_embed") for k in missing):
            with torch.no_grad():  # new SpecAugment mask embedding (not in the checkpoint)
                p.uniform_()
    old = model.lm_head
    new = torch.nn.Linear(old.in_features, len(labels), bias=True)
    with torch.no_grad():
        new.weight.normal_(0.0, new_row_std)
        new.bias.zero_()
        n_copied = 0
        if keep_rows is not None and head_is_pretrained:
            if max((r for r in keep_rows if r is not None), default=-1) >= old.out_features:
                warnings.warn("keep_rows exceed the pretrained head size; using a fresh head")
            else:
                for i, r in enumerate(keep_rows):
                    if r is not None:
                        new.weight[i] = old.weight[r].float()
                        if old.bias is not None:
                            new.bias[i] = old.bias[r].float()
                        n_copied += 1
    model.lm_head = new.to(old.weight.device)
    model.config.vocab_size = len(labels)
    model.config.pad_token_id = 0
    model.config.ctc_loss_reduction = "mean"
    model.config.ctc_zero_infinity = True
    for k, v in overrides.items():
        setattr(model.config, k, v)
    if freeze_feature_encoder and hasattr(model, "freeze_feature_encoder"):
        model.freeze_feature_encoder()
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if verbose:
        print(f"[model] {type(model).__name__}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params, "
              f"head {len(labels)} labels, {n_copied} rows copied from pretrained head"
              f"{'' if head_is_pretrained else ' (base has no CTC head)'}")
    return model


def preproc_kind_for(model) -> str:
    return "w2v_bert" if getattr(model.config, "model_type", "") == "wav2vec2-bert" else "layernorm"


def load_feature_extractor(base: str, kind: str):
    if kind != "w2v_bert":
        return None
    from transformers import AutoFeatureExtractor

    try:
        return AutoFeatureExtractor.from_pretrained(base)
    except Exception:
        from transformers import SeamlessM4TFeatureExtractor

        warnings.warn(f"no preprocessor_config.json in {base}; using default SeamlessM4TFeatureExtractor")
        return SeamlessM4TFeatureExtractor()


# --------------------------------------------------------------------------------------
# rows / label encoding
# --------------------------------------------------------------------------------------


def encode_text(text: str, char2id: dict[str, int], unknown: Counter | None = None) -> list[int]:
    ids = []
    for ch in " ".join((text or "").split()):
        i = char2id.get(ch)
        if i is None:
            if unknown is not None:
                unknown[ch] += 1
            continue
        ids.append(i)
    # dropping chars can leave double / edge spaces
    out: list[int] = []
    sp = char2id.get(SPACE)
    for i in ids:
        if i == sp and (not out or out[-1] == sp):
            continue
        out.append(i)
    while out and out[-1] == sp:
        out.pop()
    return out


def prepare_rows(rows: list[dict], labels: list[str], *, min_dur: float = 0.5, max_dur: float = 30.0,
                 max_chars_per_sec: float = 30.0, text_col: str = "text") -> tuple[list[dict], dict]:
    """Encode labels and filter rows. Adds ``label_ids`` (list[int]). Returns (rows, stats)
    where stats holds only counts (never text)."""
    from .audio import duration_seconds

    char2id = {c: i for i, c in enumerate(labels) if c != BLANK}
    unknown: Counter = Counter()
    kept = []
    drop = Counter()
    for r in rows:
        d = float(r.get("duration") or 0.0)
        if d <= 0:
            d = duration_seconds(r["path"])
        ids = encode_text(r.get(text_col, ""), char2id, unknown)
        if not ids:
            drop["empty_text"] += 1
            continue
        if d < min_dur:
            drop["too_short"] += 1
            continue
        if max_dur and d > max_dur:
            drop["too_long"] += 1
            continue
        if len(ids) / max(d, 1e-3) > max_chars_per_sec:
            drop["too_many_chars_per_sec"] += 1
            continue
        kept.append({**r, "duration": d, "label_ids": ids})
    stats = {"kept": len(kept), "dropped": dict(drop), "unknown_chars": dict(unknown.most_common())}
    return kept, stats


# --------------------------------------------------------------------------------------
# augmentation
# --------------------------------------------------------------------------------------


@dataclass
class AugmentConfig:
    speed_prob: float = 0.0
    speeds: tuple = (0.9, 1.0, 1.1)
    gain_prob: float = 0.0
    gain_db: tuple = (-6.0, 6.0)
    noise_prob: float = 0.0
    snr_db: tuple = (5.0, 30.0)
    noise_types: tuple = ("white", "pink", "brown")
    noise_dir: str | None = None  # optional folder of noise recordings (wav/flac/mp3)
    lowpass_prob: float = 0.0  # band-limit (WhatsApp / MP3-like bandwidth)
    lowpass_hz: tuple = (3400.0, 7500.0)
    highpass_prob: float = 0.0
    highpass_hz: tuple = (80.0, 300.0)
    phone_prob: float = 0.0  # 8 kHz round trip + 8-bit mu-law quantisation
    reverb_prob: float = 0.0  # synthetic exponential-decay RIR
    rt60_s: tuple = (0.15, 0.6)

    @classmethod
    def from_dict(cls, d: dict | None) -> "AugmentConfig | None":
        if not d:
            return None
        names = {f.name for f in fields(cls)}
        bad = set(d) - names
        if bad:
            raise ValueError(f"unknown augmentation keys {sorted(bad)}")
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})

    def active(self) -> bool:
        return any(getattr(self, k) > 0 for k in ("speed_prob", "gain_prob", "noise_prob", "lowpass_prob",
                                                   "highpass_prob", "phone_prob", "reverb_prob"))


def _colored_noise(n: int, kind: str, rng: np.random.Generator) -> np.ndarray:
    w = rng.standard_normal(n).astype(np.float32)
    if kind == "white" or n < 4:
        return w
    spec = np.fft.rfft(w)
    f = np.arange(spec.shape[0], dtype=np.float32)
    f[0] = 1.0
    spec = spec / (np.sqrt(f) if kind == "pink" else f)
    return np.fft.irfft(spec, n).astype(np.float32)


def _resample_ratio(x: np.ndarray, up: int, down: int) -> np.ndarray:
    from scipy.signal import resample_poly

    g = math.gcd(up, down)
    return resample_poly(x, up // g, down // g).astype(np.float32)


class Augmentor:
    def __init__(self, cfg: AugmentConfig, sr: int = TARGET_SR):
        self.cfg = cfg
        self.sr = sr
        self._noise_files: list[str] | None = None

    def _noise_file_list(self) -> list[str]:
        if self._noise_files is None:
            files: list[str] = []
            if self.cfg.noise_dir and Path(self.cfg.noise_dir).is_dir():
                files = sorted(str(p) for p in Path(self.cfg.noise_dir).rglob("*")
                               if p.suffix.lower() in {".wav", ".flac", ".mp3", ".ogg"})
            self._noise_files = files
        return self._noise_files

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        from scipy.signal import butter, fftconvolve, sosfilt

        c, sr = self.cfg, self.sr
        x = np.asarray(x, dtype=np.float32)
        if c.speed_prob > 0 and rng.random() < c.speed_prob:
            s = float(rng.choice(c.speeds))
            if abs(s - 1.0) > 1e-3:  # speed s: play s x faster -> fewer samples
                x = _resample_ratio(x, 100, int(round(100 * s)))
        if c.reverb_prob > 0 and rng.random() < c.reverb_prob:
            rt60 = rng.uniform(*c.rt60_s)
            n = int(sr * rt60)
            t = np.arange(n) / sr
            rir = rng.standard_normal(n).astype(np.float32) * np.exp(-6.9 * t / rt60).astype(np.float32)
            rir[0] = 1.0
            rir /= np.sqrt((rir ** 2).sum())
            x = fftconvolve(x, rir)[: len(x)].astype(np.float32)
        if c.noise_prob > 0 and rng.random() < c.noise_prob and len(x) > 0:
            files = self._noise_file_list()
            if files and rng.random() < 0.5:
                nz = load_audio(files[int(rng.integers(len(files)))], sr)
                if len(nz) < len(x):
                    nz = np.tile(nz, int(np.ceil(len(x) / max(len(nz), 1))))
                st = int(rng.integers(0, len(nz) - len(x) + 1))
                nz = nz[st: st + len(x)]
            else:
                nz = _colored_noise(len(x), str(rng.choice(c.noise_types)), rng)
            snr = rng.uniform(*c.snr_db)
            ps = float((x ** 2).mean()) + 1e-10
            pn = float((nz ** 2).mean()) + 1e-10
            x = x + nz * np.float32(math.sqrt(ps / (pn * 10 ** (snr / 10))))
        if c.highpass_prob > 0 and rng.random() < c.highpass_prob:
            sos = butter(4, rng.uniform(*c.highpass_hz), btype="highpass", fs=sr, output="sos")
            x = sosfilt(sos, x).astype(np.float32)
        if c.lowpass_prob > 0 and rng.random() < c.lowpass_prob:
            fc = min(rng.uniform(*c.lowpass_hz), sr / 2 * 0.95)
            sos = butter(int(rng.integers(4, 9)), fc, btype="lowpass", fs=sr, output="sos")
            x = sosfilt(sos, x).astype(np.float32)
        if c.phone_prob > 0 and rng.random() < c.phone_prob:
            n0 = len(x)
            x = _resample_ratio(_resample_ratio(x, 8000, sr), sr, 8000)[:n0]
            peak = float(np.abs(x).max()) + 1e-8
            y = np.clip(x / peak, -1, 1)
            mu = 255.0
            q = np.round((np.sign(y) * np.log1p(mu * np.abs(y)) / np.log1p(mu) + 1) / 2 * mu)
            y = q / mu * 2 - 1
            x = (np.sign(y) * ((1 + mu) ** np.abs(y) - 1) / mu * peak).astype(np.float32)
        if c.gain_prob > 0 and rng.random() < c.gain_prob:
            x = x * np.float32(10 ** (rng.uniform(*c.gain_db) / 20))
        peak = float(np.abs(x).max()) if len(x) else 0.0
        if peak > 1.0:
            x = x / np.float32(peak)
        return x.astype(np.float32)


# --------------------------------------------------------------------------------------
# dataset / collator
# --------------------------------------------------------------------------------------


class CTCDataset:
    """Map-style dataset over prepared rows (see :func:`prepare_rows`)."""

    def __init__(self, rows: list[dict], preproc: dict, feature_extractor=None,
                 augment: AugmentConfig | None = None, seed: int = 0):
        self.rows = rows
        self.preproc = preproc
        self.fe = feature_extractor
        self.aug = Augmentor(augment, int(preproc.get("sample_rate", TARGET_SR))) if augment and augment.active() else None
        self.seed = seed
        self._calls = 0

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def durations(self) -> list[float]:
        return [float(r["duration"]) for r in self.rows]

    def __getitem__(self, idx: int) -> dict:
        import torch

        r = self.rows[idx]
        sr = int(self.preproc.get("sample_rate", TARGET_SR))
        x = load_audio(r["path"], sr)
        if self.aug is not None:
            self._calls += 1
            rng = np.random.default_rng([self.seed, int(idx), torch.initial_seed() % (2 ** 32), self._calls])
            x = self.aug(x, rng)
        feats = preprocess(x, self.preproc, self.fe)
        return {"input": feats, "labels": np.asarray(r["label_ids"], dtype=np.int64), "seconds": len(x) / sr}


@dataclass
class CTCCollator:
    key: str = "input_values"
    padding_value: float = 0.0

    @classmethod
    def for_preproc(cls, preproc: dict, feature_extractor=None) -> "CTCCollator":
        pv = float(getattr(feature_extractor, "padding_value", 0.0) or 0.0) if feature_extractor is not None else 0.0
        return cls(input_key(preproc), pv)

    def __call__(self, items: list[dict]) -> dict:
        import torch

        from .decoding import pad_inputs

        x, mask, _ = pad_inputs([it["input"] for it in items], self.padding_value)
        L = max(len(it["labels"]) for it in items)
        labels = torch.full((len(items), L), -100, dtype=torch.long)
        for i, it in enumerate(items):
            labels[i, : len(it["labels"])] = torch.from_numpy(it["labels"])
        return {self.key: x, "attention_mask": mask, "labels": labels,
                "seconds": float(sum(it["seconds"] for it in items))}


# --------------------------------------------------------------------------------------
# sampler
# --------------------------------------------------------------------------------------


class DurationBatchSampler:
    """Weighted, duration-bucketed batch sampler.

    Per epoch every row ``i`` is drawn ``floor(w_i)`` times plus once more with probability
    ``frac(w_i)`` (so an epoch is ~``sum(w)`` samples; fractional weights subsample). Drawn
    samples are sorted by (jittered) duration and packed so that
    ``n_items * longest <= max_batch_seconds`` (padded audio), then batches are shuffled.
    Deterministic given ``(seed, epoch)``; ``set_epoch`` advances it.
    """

    def __init__(self, durations: Sequence[float], weights: Sequence[float], max_batch_seconds: float,
                 max_batch_items: int = 256, seed: int = 0, jitter: float = 0.1):
        assert len(durations) == len(weights)
        self.d = np.asarray(durations, dtype=np.float64)
        self.w = np.asarray(weights, dtype=np.float64)
        self.max_s = float(max_batch_seconds)
        self.max_items = int(max_batch_items)
        self.seed = int(seed)
        self.jitter = float(jitter)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def plan(self, epoch: int | None = None) -> list[list[int]]:
        rng = np.random.default_rng([self.seed, self.epoch if epoch is None else epoch])
        base = np.floor(self.w).astype(np.int64)
        extra = rng.random(len(self.w)) < (self.w - base)
        counts = base + extra.astype(np.int64)
        idx = np.repeat(np.arange(len(self.w)), counts)
        if len(idx) == 0:
            return []
        key = self.d[idx] * (1.0 + self.jitter * (rng.random(len(idx)) - 0.5))
        idx = idx[np.argsort(key, kind="stable")]
        batches: list[list[int]] = []
        cur: list[int] = []
        longest = 0.0
        for i in idx.tolist():
            d = self.d[i]
            new_longest = max(longest, d)
            if cur and (new_longest * (len(cur) + 1) > self.max_s or len(cur) >= self.max_items):
                batches.append(cur)
                cur, new_longest = [], d
            cur.append(i)
            longest = new_longest
        if cur:
            batches.append(cur)
        perm = rng.permutation(len(batches))
        return [batches[p] for p in perm]

    def __iter__(self):
        return iter(self.plan())

    def __len__(self) -> int:
        return len(self.plan())


def row_weights(rows: list[dict], source_weights: dict[str, float] | None = None, default: float = 1.0) -> list[float]:
    """Row weights from ``row['_weight']`` (manifest entry weight) times ``source_weights[source]``."""
    sw = source_weights or {}
    return [float(r.get("_weight", default)) * float(sw.get(r.get("source", ""), 1.0)) for r in rows]


def augment_to_dict(a: AugmentConfig | None) -> dict | None:
    return asdict(a) if a else None
