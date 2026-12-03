"""Dependency-light helpers for converted Omnilingual ASR CTC models.

Only needs ``torch`` (or numpy) and the ``omniasr_tokenizer.json`` written by
``convert_omniasr_to_hf.py``. Reproduces the upstream omnilingual-asr
inference pipeline:

* ``normalize_waveform``: ``torch.nn.functional.layer_norm(wav, wav.shape)``
  (eps=1e-5, per utterance, 16 kHz mono) -- upstream preprocessing.
* ``ctc_greedy_decode``: argmax -> collapse repeats -> SentencePiece decode
  (control pieces incl. the blank id 0 dropped, unk -> " ⁇ ", "▁" -> space).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

SPACE = "▁"
UNK_SURFACE = " ⁇ "


def load_meta(path_or_dir: str | Path) -> dict:
    p = Path(path_or_dir)
    if p.is_dir():
        p = p / "omniasr_tokenizer.json"
    return json.loads(p.read_text(encoding="utf-8"))


def normalize_waveform(wav):
    """Upstream normalisation of a single 1-D waveform (torch tensor or numpy)."""
    try:
        import torch

        if isinstance(wav, torch.Tensor):
            wav = wav.float()
            return torch.nn.functional.layer_norm(wav, wav.shape)
    except ImportError:  # pragma: no cover
        pass
    import numpy as np

    wav = np.asarray(wav, dtype=np.float32)
    return ((wav - wav.mean()) / np.sqrt(wav.var() + 1e-5)).astype(np.float32)


def spm_decode_ids(ids: Iterable[int], meta: dict) -> str:
    """Pure-python equivalent of ``SentencePieceProcessor.decode(ids)``."""
    pieces, types = meta["pieces"], meta["types"]
    out: list[str] = []
    byte_buf = bytearray()
    first = True

    def flush():
        if byte_buf:
            out.append(byte_buf.decode("utf-8", errors="replace"))
            byte_buf.clear()

    for i in ids:
        i = int(i)
        t = types[i]
        if t in ("control", "unused"):
            continue
        if t == "byte":
            byte_buf.append(int(pieces[i][3:5], 16))  # "<0xNN>"
            first = False
            continue
        flush()
        if t == "unk":
            s = UNK_SURFACE
        else:
            s = pieces[i]
            if first and meta.get("add_dummy_prefix", True) and s.startswith(SPACE):
                s = s[len(SPACE):]
            s = s.replace(SPACE, " ")
        first = False
        out.append(s)
    flush()
    return "".join(out)


def ctc_collapse(ids: Sequence[int]) -> list[int]:
    """Collapse consecutive duplicates (the blank is removed later as a control piece)."""
    res, prev = [], None
    for i in ids:
        i = int(i)
        if i != prev:
            res.append(i)
        prev = i
    return res


def ctc_greedy_decode(logits, meta: dict, lengths=None) -> list[str]:
    """logits: (B, T, V) tensor; lengths: optional valid frame counts per item."""
    pred = logits.argmax(-1)
    texts = []
    blank = meta.get("blank_id", 0)
    for b in range(pred.shape[0]):
        seq = pred[b].tolist()
        if lengths is not None:
            seq = seq[: int(lengths[b])]
        ids = [i for i in ctc_collapse(seq) if i != blank]
        texts.append(spm_decode_ids(ids, meta))
    return texts
