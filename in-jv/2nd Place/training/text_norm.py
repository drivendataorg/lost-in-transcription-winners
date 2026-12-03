"""Scorer-equivalent text normalization.

Behavioral reimplementation of the normalizer in the organizers' public
scoring script (score.py in drivendataorg/lost-in-transcription-runtime),
which is applied to BOTH references and predictions before WER. Training
targets passed through this function make the model natively emit
scoring-shaped text. Keep byte-for-byte behavior in sync with upstream —
`scripts/eval_dev.py` always scores through the official script, so any
drift here only affects training targets, not reported numbers.

This Source Code Form is subject to the terms of the Mozilla Public
License, v. 2.0. If a copy of the MPL was not distributed with this file,
You can obtain one at https://mozilla.org/MPL/2.0/.
"""

from __future__ import annotations

import re

_BRACKETED = re.compile(r"\[[^\]]+\]")
_UNINTELLIGIBLE_PAREN = re.compile(r"\(\?+\)")
_WORD_PAREN = re.compile(r"\(([^()]*)\)")
_PUNCTUATION_OTHER = re.compile('[¿¡";:]+')
_COMMA = re.compile(",+")
_SENTENCE_INITIAL = re.compile(r"(^\s*|[.!?—]\s*)([^\W\d_])([^\W\d_]?)")
_SENTENCE_END = re.compile("[!?]+")
_MULTISPACE = re.compile("  +")


def _lowercase_sentence_initial(match: re.Match) -> str:
    delimiter, first, second = match.group(1), match.group(2), match.group(3)
    if first.isupper() and not (second and second.isupper()):
        first = first.lower()
    return delimiter + first + second


def normalize_text(text: str) -> str:
    """Canonical scoring form of a transcript (mirrors official score.py)."""
    text = text.replace("~", "")
    text = re.sub(_BRACKETED, " ", text)
    text = re.sub(_UNINTELLIGIBLE_PAREN, " ", text)
    text = re.sub(_WORD_PAREN, r"\1", text)
    text = text.replace("#x27;", "'")
    text = re.sub(_PUNCTUATION_OTHER, " ", text)
    text = re.sub(_SENTENCE_INITIAL, _lowercase_sentence_initial, text)
    text = text.replace("—", ", ")
    text = re.sub(_COMMA, " ", text)
    text = re.sub(_SENTENCE_END, " ", text)
    text = text.replace("...", "!ELLIPSIS!").replace(".", " ").replace("!ELLIPSIS!", "...")
    while " ... " in text:
        text = text.replace(" ... ", " ")
    text = re.sub(_MULTISPACE, " ", text)
    return text


_FOLD_TABLE = str.maketrans({
    "ê": "e", "è": "e", "ě": "e", "Ê": "E", "È": "E", "Ě": "E",
    "ḍ": "d", "Ḍ": "D", "ṭ": "t", "Ṭ": "T",
    "’": "'", "‘": "'", "“": '"', "”": '"',
})


def fold_diacritics(text: str, aggressive: bool = False) -> str:
    """Fold Jember/Bausastra orthography toward dev-reference conventions.

    Targeted mapping (per text_stats 2026-08-28: dev's only non-ASCII
    char is é, so é is KEPT): ê/è/ě→e, ḍ→d, ṭ→t, curly quotes→straight.
    aggressive=True NFD-strips every combining mark instead (é included).
    Apply to TRAINING TARGETS only — the scorer itself never folds.
    """
    if not aggressive:
        return text.translate(_FOLD_TABLE)
    import unicodedata

    decomposed = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in decomposed
                       if not unicodedata.combining(ch))
    return unicodedata.normalize("NFC", stripped)


def compute_wer(references: list[str], hypotheses: list[str]) -> float:
    """Corpus-level WER after normalization (matches the official metric)."""
    import jiwer

    return jiwer.wer(
        [normalize_text(r) for r in references],
        [normalize_text(h) for h in hypotheses],
    )
