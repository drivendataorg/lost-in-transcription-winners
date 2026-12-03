"""Inference + decoding shared by ``scripts/decode_dev.py`` and the submission ``main.py``.

Self-contained on purpose: it only needs ``numpy``, ``torch`` and ``transformers``
(``pyctcdecode``/``kenlm`` are optional) and does not import other ``lit_nah``
modules, so the file can be copied next to ``main.py`` inside ``submission.zip``.

Main entry points
-----------------
* :func:`load_model_dir` -> :class:`CTCModel` (model + labels + preprocessing, per the
  model-dir contract of ``lit_nah.modeldir``).
* :func:`infer_logprobs` (list of 16 kHz waveforms -> list of ``[T, V]`` float32 log-probs),
  with long-audio chunking (``chunk_s`` / ``overlap_s``) and stitching.
* :func:`average_logprobs` for ensembles of models sharing one label list.
* :func:`greedy_decode_logprobs`.
* :class:`LMDecoderBank`: per-language pyctcdecode decoders (ARPA/KenLM), cached;
  falls back to greedy when pyctcdecode/kenlm cannot be imported.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

VOCAB_FILE = "lit_vocab.json"
PREPROC_FILE = "lit_preproc.json"


# --------------------------------------------------------------------------------------
# model dir
# --------------------------------------------------------------------------------------


@dataclass
class CTCModel:
    model: Any  # transformers *ForCTC
    labels: list[str]
    blank_id: int
    preproc: dict
    feature_extractor: Any = None  # only for kind == "w2v_bert"
    name: str = ""
    _hop: float | None = None

    @property
    def device(self):
        return next(self.model.parameters()).device


def load_model_dir(model_dir: str | Path, device: str | None = None, dtype: str | None = None) -> CTCModel:
    """Load a model dir (contract in ``lit_nah.modeldir``). ``dtype``: None|"fp32"|"bf16"|"fp16"."""
    import torch
    from transformers import AutoModelForCTC

    model_dir = Path(model_dir)
    vocab = json.loads((model_dir / VOCAB_FILE).read_text(encoding="utf-8"))
    pp_path = model_dir / PREPROC_FILE
    preproc = (json.loads(pp_path.read_text(encoding="utf-8")) if pp_path.exists()
               else {"kind": "layernorm", "eps": 1e-5, "sample_rate": 16000})
    torch_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(dtype or "", torch.float32)
    import transformers

    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    dkw = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"  # torch_dtype deprecated in 4.56
    q_path = model_dir / "int8_weights.safetensors"  # int8 weight-only storage (scripts/quantize_int8.py, from sp-nh)
    if q_path.exists():
        from safetensors.torch import load_file
        from transformers import AutoConfig

        model = AutoModelForCTC.from_config(AutoConfig.from_pretrained(str(model_dir)), **{dkw: torch_dtype})
        q = load_file(str(q_path))
        sd = {}
        for k, t in q.items():
            if k.endswith(".__scale"):
                continue
            s = q.get(k + ".__scale")
            sd[k] = (t.float() * s[:, None]).to(torch_dtype) if s is not None else t.to(torch_dtype) if t.is_floating_point() else t
        del q
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if unexpected or [m for m in missing if "masked_spec_embed" not in m]:
            raise ValueError(f"{model_dir}: int8 state dict mismatch: missing {missing[:5]} unexpected {unexpected[:5]}")
        del sd
    else:
        model = AutoModelForCTC.from_pretrained(str(model_dir), **{dkw: torch_dtype})
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    fe = None
    if preproc.get("kind") == "w2v_bert":
        from transformers import AutoFeatureExtractor

        fe = AutoFeatureExtractor.from_pretrained(str(model_dir))
    labels = vocab["labels"]
    if model.config.vocab_size != len(labels):
        raise ValueError(f"{model_dir}: vocab_size {model.config.vocab_size} != {len(labels)} labels")
    return CTCModel(model, labels, int(vocab.get("blank_id", 0)), preproc, fe, model_dir.name)


# --------------------------------------------------------------------------------------
# preprocessing
# --------------------------------------------------------------------------------------


def layer_norm_waveform(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """== torch.nn.functional.layer_norm(w, w.shape) (upstream omniASR preprocessing)."""
    x = np.asarray(x, dtype=np.float32)
    m = x.mean(dtype=np.float64)
    v = x.var(dtype=np.float64)
    return ((x - m) / np.sqrt(v + eps)).astype(np.float32)


def preprocess(wav: np.ndarray, preproc: dict, feature_extractor=None) -> np.ndarray:
    """One waveform -> model input without batch dim: ``[L]`` (wav2vec2) or ``[T, F]`` (w2v-BERT)."""
    kind = preproc.get("kind", "layernorm")
    if kind == "layernorm":
        return layer_norm_waveform(wav, float(preproc.get("eps", 1e-5)))
    if kind == "raw":
        return np.asarray(wav, dtype=np.float32)
    if kind == "w2v_bert":
        if feature_extractor is None:
            raise ValueError("w2v_bert preprocessing needs a feature extractor")
        out = feature_extractor(np.asarray(wav, dtype=np.float32), sampling_rate=int(preproc.get("sample_rate", 16000)),
                                return_tensors="np", return_attention_mask=True)
        feats = out["input_features"][0]
        if "attention_mask" in out:
            feats = feats[: int(out["attention_mask"][0].sum())]
        return feats.astype(np.float32)
    raise ValueError(f"unknown preproc kind {kind!r}")


def input_key(preproc: dict) -> str:
    return "input_features" if preproc.get("kind") == "w2v_bert" else "input_values"


def pad_inputs(items: Sequence[np.ndarray], padding_value: float = 0.0):
    """Pad 1-D ``[L]`` or 2-D ``[T, F]`` arrays -> (tensor, attention_mask LongTensor, lengths)."""
    import torch

    lens = [int(a.shape[0]) for a in items]
    T = max(lens)
    shape = (len(items), T) + tuple(items[0].shape[1:])
    x = np.full(shape, padding_value, dtype=np.float32)
    mask = np.zeros((len(items), T), dtype=np.int64)
    for i, a in enumerate(items):
        x[i, : a.shape[0]] = a
        mask[i, : a.shape[0]] = 1
    return torch.from_numpy(x), torch.from_numpy(mask), lens


def output_lengths(model, input_lengths: Sequence[int]) -> list[int]:
    import torch

    lens = model._get_feat_extract_output_lengths(torch.tensor(list(input_lengths), dtype=torch.long))
    return [int(v) for v in lens]


# --------------------------------------------------------------------------------------
# chunked inference
# --------------------------------------------------------------------------------------


def chunk_bounds(n: int, sr: int = 16000, chunk_s: float = 30.0, overlap_s: float = 2.0) -> list[tuple[int, int]]:
    """Sample ranges covering ``[0, n)``. All chunks have length ``chunk`` when ``n > chunk``
    (the last one is shifted back), so a batch of chunks of one utterance needs no padding."""
    chunk = int(round(chunk_s * sr))
    if n <= chunk or chunk <= 0:
        return [(0, n)]
    step = max(1, chunk - int(round(overlap_s * sr)))
    bounds = []
    s = 0
    while True:
        if s + chunk >= n:
            bounds.append((max(0, n - chunk), n))
            break
        bounds.append((s, s + chunk))
        s += step
    # drop a duplicated final chunk (possible when n - chunk == previous start)
    out = []
    for b in bounds:
        if not out or b != out[-1]:
            out.append(b)
    return out


def frame_hop(m: "CTCModel") -> float:
    """Output frame hop in input samples (320 for wav2vec2, 640 for w2v-BERT + adapter),
    measured from the preprocessing + ``_get_feat_extract_output_lengths``; cached."""
    if getattr(m, "_hop", None):
        return m._hop
    sr = int(m.preproc.get("sample_rate", 16000))
    L1, L2 = 10 * sr, 20 * sr
    f1 = preprocess(np.zeros(L1, np.float32) + 1e-3, m.preproc, m.feature_extractor).shape[0]
    f2 = preprocess(np.zeros(L2, np.float32) + 1e-3, m.preproc, m.feature_extractor).shape[0]
    o1, o2 = output_lengths(m.model, [f1, f2])
    m._hop = (L2 - L1) / max(1, o2 - o1)
    return m._hop


def stitch(chunks: Sequence[np.ndarray], bounds: Sequence[tuple[int, int]], hop: float | None = None) -> np.ndarray:
    """Join per-chunk ``[T_i, V]`` arrays on a global frame grid.

    Chunk ``i`` starting at sample ``s`` covers global frames ``round(s / hop) + k``. In each
    overlap the split point is the middle of the overlap: the earlier chunk supplies the
    frames before it, the later chunk the frames from it on. ``hop`` defaults to
    ``(e - s) / T`` of the first chunk (approximate; pass the exact hop when known).
    """
    if len(chunks) == 1:
        return chunks[0]
    if hop is None:
        hop = (bounds[0][1] - bounds[0][0]) / max(1, chunks[0].shape[0])
    offs = [int(round(s / hop)) for s, _ in bounds]
    parts = []
    for i, lp in enumerate(chunks):
        lo = 0 if i == 0 else int(round((bounds[i - 1][1] + bounds[i][0]) / 2 / hop))
        hi = (offs[i] + lp.shape[0]) if i == len(chunks) - 1 else int(round((bounds[i][1] + bounds[i + 1][0]) / 2 / hop))
        a, b = max(0, lo - offs[i]), min(lp.shape[0], hi - offs[i])
        if b > a:
            parts.append(lp[a:b])
    return np.concatenate(parts, axis=0)


def _autocast(device, amp: str | None):
    import contextlib

    import torch

    dev_type = device.type if hasattr(device, "type") else str(device).split(":")[0]
    if amp in ("bf16", "fp16") and dev_type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16 if amp == "bf16" else torch.float16)
    return contextlib.nullcontext()


def infer_logprobs(
    m: CTCModel,
    wavs: Sequence[np.ndarray],
    chunk_s: float = 30.0,
    overlap_s: float = 2.0,
    max_batch_seconds: float = 120.0,
    max_batch_items: int = 32,
    amp: str | None = None,
) -> list[np.ndarray]:
    """16 kHz mono float waveforms -> list of ``[T, V]`` float32 CTC log-probs.

    Every utterance is split into chunks (``chunk_bounds``); each chunk is preprocessed on its
    own (like a training segment), chunks of all utterances are batched by length (padded,
    with attention mask) and the per-chunk outputs are stitched back together.
    """
    import torch

    sr = int(m.preproc.get("sample_rate", 16000))
    jobs = []  # (utt index, chunk index, bounds, model input)
    per_utt_bounds = []
    for ui, w in enumerate(wavs):
        w = np.asarray(w, dtype=np.float32)
        if w.shape[0] < sr // 10:  # < 0.1 s: pad with zeros so the CNN yields frames
            w = np.pad(w, (0, sr // 10 - w.shape[0]))
        b = chunk_bounds(len(w), sr, chunk_s, overlap_s)
        per_utt_bounds.append(b)
        for ci, (s, e) in enumerate(b):
            jobs.append((ui, ci, e - s, preprocess(w[s:e], m.preproc, m.feature_extractor)))
    order = sorted(range(len(jobs)), key=lambda j: -jobs[j][2])
    results: dict[tuple[int, int], np.ndarray] = {}
    key = input_key(m.preproc)
    pad_val = float(getattr(m.feature_extractor, "padding_value", 0.0) or 0.0) if m.feature_extractor else 0.0
    dev = m.device
    i = 0
    model = m.model
    was_training = model.training
    model.eval()
    try:
        while i < len(order):
            batch = [order[i]]
            longest = jobs[order[i]][2]
            i += 1
            while (i < len(order) and len(batch) < max_batch_items
                   and longest * (len(batch) + 1) <= max_batch_seconds * sr):
                batch.append(order[i])
                i += 1
            x, mask, lens = pad_inputs([jobs[j][3] for j in batch], pad_val)
            x = x.to(dev, dtype=next(model.parameters()).dtype)
            mask = mask.to(dev)
            with torch.inference_mode(), _autocast(dev, amp):
                logits = model(**{key: x}, attention_mask=mask).logits
            lp = torch.log_softmax(logits.float(), dim=-1).cpu().numpy()
            olens = output_lengths(model, lens)
            for bi, j in enumerate(batch):
                t = min(olens[bi], lp.shape[1])
                results[(jobs[j][0], jobs[j][1])] = lp[bi, :t]
    finally:
        model.train(was_training)
    out = []
    for ui, b in enumerate(per_utt_bounds):
        out.append(stitch([results[(ui, ci)] for ci in range(len(b))], b, frame_hop(m) if len(b) > 1 else None))
    return out


def average_logprobs(lps: Sequence[np.ndarray], weights: Sequence[float] | None = None,
                     mode: str = "logprob") -> np.ndarray:
    """Ensemble frame posteriors of models with identical labels and frame rate.

    ``mode="logprob"``: weighted mean of log-probs, renormalised per frame;
    ``mode="prob"``: log of the weighted mean of probabilities. Lengths may differ by a
    frame or two (chunking) and are trimmed to the shortest.
    """
    if len(lps) == 1:
        return np.asarray(lps[0], dtype=np.float32)
    T = min(a.shape[0] for a in lps)
    V = {a.shape[1] for a in lps}
    if len(V) != 1:
        raise ValueError("cannot average models with different vocab sizes")
    w = np.asarray(weights if weights is not None else [1.0] * len(lps), dtype=np.float64)
    w = w / w.sum()
    stack = np.stack([np.asarray(a[:T], dtype=np.float64) for a in lps])  # [M, T, V]
    if mode == "prob":
        mx = stack.max(axis=0, keepdims=True)
        avg = np.log(np.einsum("m,mtv->tv", w, np.exp(stack - mx))) + mx[0]
    else:
        avg = np.einsum("m,mtv->tv", w, stack)
    avg = avg - _logsumexp(avg, axis=-1)[:, None]
    return avg.astype(np.float32)


def _logsumexp(a: np.ndarray, axis: int = -1) -> np.ndarray:
    mx = a.max(axis=axis, keepdims=True)
    return (np.log(np.exp(a - mx).sum(axis=axis, keepdims=True)) + mx).squeeze(axis)


# --------------------------------------------------------------------------------------
# decoding
# --------------------------------------------------------------------------------------


def clean_text(text: str) -> str:
    """Same as ``lit_nah.textnorm.postprocess_hypothesis``."""
    t = unicodedata.normalize("NFC", text)
    t = t.replace("▁", " ").replace("<unk>", " ").replace("⁇", " ")
    return " ".join(t.split())


def greedy_decode_logprobs(lp: np.ndarray, labels: Sequence[str], blank_id: int = 0) -> str:
    ids = np.asarray(lp).argmax(-1)
    out = []
    prev = -1
    for i in ids:
        i = int(i)
        if i != prev and i != blank_id:
            out.append(labels[i])
        prev = i
    return clean_text("".join(out))


def arpa_unigrams(path: str | Path) -> list[str]:
    """Words of the ``\\1-grams:`` section (without <s>, </s>, <unk>)."""
    words = []
    in_uni = False
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith("\\1-grams:"):
                in_uni = True
                continue
            if in_uni:
                if line.startswith("\\"):
                    break
                parts = line.split("\t")
                if len(parts) >= 2 and parts[1] not in ("<s>", "</s>", "<unk>"):
                    words.append(parts[1])
    return words


def pyctcdecode_available() -> bool:
    try:
        import kenlm  # noqa: F401
        import pyctcdecode  # noqa: F401

        return True
    except Exception:
        return False


@dataclass
class LMParams:
    lm: str | None = None  # ARPA/binary path; None -> beam search without LM (or greedy)
    alpha: float = 0.5
    beta: float = 1.0
    unk_score_offset: float = -10.0
    use_lm: bool = True


@dataclass
class LMDecoderBank:
    """Per-language pyctcdecode decoders sharing one label list.

    ``params`` maps a language code (or ``"default"``) to :class:`LMParams`. Decoders are
    built lazily and cached per LM path; alpha/beta/unk offset are changed with
    ``reset_params`` so tuning does not reload the LM. If pyctcdecode/kenlm is missing the
    bank decodes greedily (``self.available`` is False).
    """

    labels: list[str]
    params: dict[str, LMParams]
    beam_width: int = 64
    blank_id: int = 0
    _cache: dict = field(default_factory=dict)
    available: bool = field(default_factory=pyctcdecode_available)

    @classmethod
    def from_json(cls, labels: list[str], path_or_dict, base_dir: str | Path | None = None,
                  lm_paths: dict[str, str] | None = None) -> "LMDecoderBank":
        """Build from ``decode_params.json``. LM paths are resolved relative to ``base_dir``;
        ``lm_paths`` (language -> path) overrides the stored paths."""
        d = path_or_dict if isinstance(path_or_dict, dict) else json.loads(Path(path_or_dict).read_text(encoding="utf-8"))
        base = Path(base_dir) if base_dir else (Path(path_or_dict).parent if not isinstance(path_or_dict, dict) else Path("."))
        params = {}
        for lang, p in d.get("per_language", {}).items():
            lm = (lm_paths or {}).get(lang, p.get("lm"))
            if lm and not Path(lm).is_absolute() and not Path(lm).exists():
                cand = base / lm
                lm = str(cand) if cand.exists() else str(base / Path(lm).name)
            params[lang] = LMParams(lm, float(p.get("alpha", 0.5)), float(p.get("beta", 1.0)),
                                    float(p.get("unk_score_offset", -10.0)), bool(p.get("use_lm", True)))
        return cls(labels, params, int(d.get("beam_width", 64)), int(d.get("blank_id", 0)))

    def params_for(self, lang: str | None) -> LMParams | None:
        if lang is not None and lang in self.params:
            return self.params[lang]
        return self.params.get("default")

    def _decoder(self, lm_path: str | None):
        key = lm_path or ""
        if key not in self._cache:
            from pyctcdecode import build_ctcdecoder

            if lm_path:
                self._cache[key] = build_ctcdecoder(list(self.labels), kenlm_model_path=str(lm_path),
                                                    unigrams=arpa_unigrams(lm_path) if str(lm_path).endswith(".arpa") else None)
            else:
                self._cache[key] = build_ctcdecoder(list(self.labels))
        return self._cache[key]

    def decode(self, lp: np.ndarray, lang: str | None = None, params: LMParams | None = None) -> str:
        p = params or self.params_for(lang)
        if p is None or not p.use_lm or not self.available:
            return greedy_decode_logprobs(lp, self.labels, self.blank_id)
        dec = self._decoder(p.lm)
        if p.lm and getattr(dec, "_language_model", None) is not None:
            dec.reset_params(alpha=float(p.alpha), beta=float(p.beta), unk_score_offset=float(p.unk_score_offset))
        return clean_text(dec.decode(np.asarray(lp, dtype=np.float32), beam_width=self.beam_width))

    def decode_ensemble(self, lps: Sequence[np.ndarray], lang: str | None, weights: Sequence[float],
                        alpha: float = 0.0, beta: float = 1.0, nbest: int = 8,
                        char_lm=None, gamma: float = 0.0) -> str:
        """Hypothesis-level ensemble for models whose CTC spikes are not frame-aligned (e.g. 1B + 3B).

        N-best from each model's LM beam search, union of candidates, rescored with
        ``sum_m w_m * log P_ctc(text | m) + alpha * ln P_LM(text) + beta * n_words``.
        """
        if len(lps) == 1:
            return self.decode(lps[0], lang)
        p = self.params_for(lang)
        if p is None or not p.use_lm or not self.available:
            return greedy_decode_logprobs(average_logprobs(lps, weights), self.labels, self.blank_id)
        import torch

        dec = self._decoder(p.lm)
        lm_obj = getattr(dec, "_language_model", None)
        if p.lm and lm_obj is not None:
            dec.reset_params(alpha=float(p.alpha), beta=float(p.beta), unk_score_offset=float(p.unk_score_offset))
        cands: dict[str, None] = {}
        for lp in lps:
            for beam in dec.decode_beams(np.asarray(lp, dtype=np.float32), beam_width=self.beam_width)[:nbest]:
                cands.setdefault(" ".join(beam[0].split()), None)
        kl = getattr(lm_obj, "_kenlm_model", None) if lm_obj is not None else None
        idx = {c: i for i, c in enumerate(self.labels)}
        tl = [torch.from_numpy(np.asarray(lp, dtype=np.float32))[:, None, :] for lp in lps]
        best, best_s = "", -math.inf
        for text in cands:
            ids = [idx[c] for c in text if c in idx]
            s = 0.0
            for w, t in zip(weights, tl):
                if ids:
                    loss = torch.nn.functional.ctc_loss(t, torch.tensor([ids]), torch.tensor([t.shape[0]]),
                                                        torch.tensor([len(ids)]), blank=self.blank_id,
                                                        reduction="sum", zero_infinity=False)
                    # an unalignable candidate (more labels + repeats than frames) gives inf: reject it,
                    # never let it score 0 (zero_infinity=True made it the best candidate)
                    s += w * (-float(loss) if math.isfinite(float(loss)) else -1e9)
                else:
                    s += w * float(t[:, 0, self.blank_id].sum())
            if kl is not None and alpha:
                s += alpha * kl.score(text, bos=True, eos=True) * math.log(10)
            s += beta * len(text.split())
            if char_lm is not None and gamma:
                cs = " ".join("▁" if ch == " " else ch for ch in " ".join(text.lower().split()))
                s += gamma * char_lm.score(cs, bos=True, eos=True) * math.log(10)
            if s > best_s:
                best, best_s = text, s
        return clean_text(best)
