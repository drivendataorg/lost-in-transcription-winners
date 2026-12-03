"""Model-directory contract shared by training, dev inference and submission main.py.

A *model dir* contains:

* the Hugging Face model (``save_pretrained``): ``config.json`` + ``model.safetensors``
  (``Wav2Vec2ForCTC`` or ``Wav2Vec2BertForCTC``; loadable with ``AutoModelForCTC``)
* ``lit_vocab.json``: ``{"labels": [...], "blank_id": 0}``. ``labels[i]`` is the string for
  output id *i*: ``""`` for the CTC blank, ``" "`` for the word delimiter, single characters
  otherwise. This list is passed unchanged to ``pyctcdecode.build_ctcdecoder``.
* ``lit_preproc.json``: ``{"kind": "layernorm", "eps": 1e-5, "sample_rate": 16000}`` for
  wav2vec2/omniASR/MMS (raw waveform, per-utterance normalisation) or
  ``{"kind": "w2v_bert", "sample_rate": 16000}`` for w2v-BERT (uses the saved
  ``preprocessor_config.json`` via ``AutoFeatureExtractor``).
* optional ``lit_train_info.json`` (provenance; never contains transcripts).
"""

from __future__ import annotations

import json
from pathlib import Path

VOCAB_FILE = "lit_vocab.json"
PREPROC_FILE = "lit_preproc.json"
INFO_FILE = "lit_train_info.json"


def save_vocab(model_dir: Path, labels: list[str], blank_id: int = 0) -> None:
    assert labels[blank_id] == "", "blank must be the empty string"
    (Path(model_dir) / VOCAB_FILE).write_text(
        json.dumps({"labels": labels, "blank_id": blank_id}, ensure_ascii=False, indent=1), encoding="utf-8"
    )


def load_vocab(model_dir: Path) -> dict:
    return json.loads((Path(model_dir) / VOCAB_FILE).read_text(encoding="utf-8"))


def save_preproc(model_dir: Path, kind: str = "layernorm", eps: float = 1e-5, sample_rate: int = 16000) -> None:
    (Path(model_dir) / PREPROC_FILE).write_text(
        json.dumps({"kind": kind, "eps": eps, "sample_rate": sample_rate}, indent=1), encoding="utf-8"
    )


def load_preproc(model_dir: Path) -> dict:
    p = Path(model_dir) / PREPROC_FILE
    if not p.exists():
        return {"kind": "layernorm", "eps": 1e-5, "sample_rate": 16000}
    return json.loads(p.read_text(encoding="utf-8"))


def greedy_decode(ids, labels: list[str], blank_id: int = 0) -> str:
    out = []
    prev = None
    for i in ids:
        i = int(i)
        if i != prev and i != blank_id:
            out.append(labels[i])
        prev = i
    return " ".join("".join(out).split())
