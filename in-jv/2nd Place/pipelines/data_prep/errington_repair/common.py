# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Shared text helpers for the Errington transcript-repair scripts in this folder.

Those scripts align the Errington field recordings with their Word transcripts, cut clips and sort the clips
into agreement tiers. This module is imported by them, not run: each script puts this folder on sys.path and
takes what it needs.

* official_normalize   the text normaliser of the organisers' scoring script (score.py). It is loaded once,
                       when this module is imported; _load_official() below shows where it comes from.
* fold_letters         lower-case, schwa -> e, accents stripped.
* align_form           the pieces of a word that MMS_FA can spell. MMS_FA is torchaudio's forced-alignment
                       model; its alphabet is a-z plus the apostrophe.
* cer_form, cer_form_folded, cer
                       a spelling-tolerant form of a text, and the character error rate (CER) between two
                       such forms. They are used to compare texts from different sources, for example the
                       output of a recogniser (such as our fine-tuned Whisper model) with a stretch of
                       transcript.

Reads:   score.py if one is found (see SCORE_PY below), otherwise training/text_norm.py of this archive.
Writes:  nothing.
Needs:   rapidfuzz, and only once cer() is called.
"""
import ast, hashlib, os, re, types, unicodedata

# Archive root = three levels above this file (pipelines/data_prep/errington_repair/common.py).
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))

# Where the normaliser is read from. First choice is the organisers' score.py, which is part of
# drivendataorg/lost-in-transcription-runtime: set LIT_SCORE_PY to its path, or place a checkout at
# <archive root>/lost-in-transcription-runtime. If no file is found there, training/text_norm.py is used
# instead; it is this archive's scorer-parity port of the same normaliser.
SCORE_PY = os.environ.get("LIT_SCORE_PY", os.path.join(REPO, "lost-in-transcription-runtime", "score.py"))
if not os.path.exists(SCORE_PY):
    SCORE_PY = os.path.join(REPO, "training", "text_norm.py")


def _load_official():
    """Load normalize_text() from the file named by SCORE_PY.

    Returns three things: the function, the SHA-256 of the file that was read, and the SHA-256 of the function
    text taken from it. The third is None when training/text_norm.py is used, because that file is imported
    whole.
    """
    src = open(SCORE_PY, encoding="utf-8").read()

    # Fallback: import the scorer-parity port as an ordinary module.
    if SCORE_PY.endswith("text_norm.py"):
        import importlib.util
        spec = importlib.util.spec_from_file_location("text_norm", SCORE_PY)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.normalize_text, hashlib.sha256(src.encode()).hexdigest(), None

    # score.py itself is not imported. The two functions needed are cut out of its source text, unchanged, and
    # executed in a small module that only provides `re`. That way the rest of the scoring script, and the
    # packages it imports, are not needed here.
    tree = ast.parse(src)
    keep = [
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name in ("_lowercase_sentence_initial", "normalize_text")
    ]
    mod = types.ModuleType("official_score_subset")
    mod.re = re
    seg = "\n\n".join(ast.get_source_segment(src, n) for n in keep)
    exec(compile("import re\n\n" + seg + "\n", SCORE_PY, "exec"), mod.__dict__)
    return mod.normalize_text, hashlib.sha256(src.encode()).hexdigest(), hashlib.sha256(seg.encode()).hexdigest()


# Loaded once, at import time. SCORE_PY_SHA256 identifies the file that was read; NORMALIZER_SRC_SHA256
# identifies the function text taken from it (None for the fallback).
official_normalize, SCORE_PY_SHA256, NORMALIZER_SRC_SHA256 = _load_official()

# The letters MMS_FA can emit.
MMS_LETTERS = set("abcdefghijklmnopqrstuvwxyz'")


def fold_letters(s):
    """Lower-case `s`, write schwa as e and curly apostrophes as straight ones, and strip accents (é -> e).

    Nothing else is filtered out here: digits, hyphens, spaces and other characters pass through.
    """
    s = s.replace("ə", "e").replace("Ə", "e").replace("’", "'").replace("‘", "'")
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return s


def align_form(word):
    """Return the alignable pieces of one word, as a list of strings made of a-z and apostrophes.

    The word is folded with fold_letters and split at every other character (hyphens, digits, punctuation).
    Apostrophes at the edges of a piece are dropped. Example: "Ab-cd," -> ["ab", "cd"]. A word with no letters
    gives an empty list.
    """
    s = fold_letters(word)
    parts = re.split(r"[^a-z']+", s)
    return [p.strip("'") for p in parts if p.strip("'")]


def cer_form(text):
    """Comparison form of a text: the official normalisation, then fold_letters, then only a-z, 0-9,
    apostrophes and single spaces are kept (hyphens become spaces).

    It is meant for comparing a recogniser output with a stretch of transcript, not for writing labels.
    """
    s = official_normalize(text or "")
    s = fold_letters(s)
    s = re.sub(r"[^a-z0-9' ]+", " ", s.replace("-", " "))
    return " ".join(s.split())


def cer_form_folded(text):
    """cer_form plus three orthographic folds: dh -> d, th -> t, apostrophes removed."""
    s = cer_form(text).replace("dh", "d").replace("th", "t").replace("'", "")
    return " ".join(s.split())


def cer(ref, hyp):
    """Character error rate: edit distance divided by len(ref). Returns None when ref is empty.

    Both strings are expected to be in one of the comparison forms above already.
    """
    from rapidfuzz.distance import Levenshtein
    if not ref:
        return None
    return Levenshtein.distance(ref, hyp) / len(ref)
