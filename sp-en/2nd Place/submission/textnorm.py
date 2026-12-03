"""Text normalisation for the Spanish-Nahuatl track.

Three layers:

1. ``official_normalize``: byte-for-byte copy of ``normalize_text`` from the
   official runtime ``score.py`` (drivendataorg/lost-in-transcription-runtime,
   commit 3087188). Scoring must always go through this function.
2. ``nahuatl_to_competition``: maps one *Nahuatl* word from common
   orthographies to the competition convention (u for /w/, k for /k/, s for /s/).
   Never apply it to Spanish words.
3. ``training_target``: the text a CTC model is trained to emit. It applies the
   official normaliser, drops things the scorer would drop anyway and optionally
   lowercases.

No competition data is embedded here. Open orthographic choices (saltillo,
ts/tz, apostrophes) are parameters to be settled from aggregate dev statistics
(see ``scripts/eda.py``).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# --------------------------------------------------------------------------------------
# 1. Official scorer normaliser (verbatim logic from score.py)
# --------------------------------------------------------------------------------------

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


def official_normalize(text: str) -> str:
    """Exact copy of the official ``normalize_text`` (do not modify)."""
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


# --------------------------------------------------------------------------------------
# 2. Nahuatl orthography -> competition convention
# --------------------------------------------------------------------------------------

_V = "aeiouáéíóú"


@dataclass(frozen=True)
class OrthographyOptions:
    """Open decisions; defaults are provisional until checked on dev statistics."""

    ts_to_tz: bool = False  # map ts -> tz
    tz_to_ts: bool = True  # map tz -> ts (competition dev refs write ts: 296 ts vs 0 tz on 2026-09-25)
    j_to_h: bool = False  # saltillo written j -> h
    h_to_j: bool = False  # saltillo written h (vowel + h + consonant/end) -> j; the public example on the
    #                        competition home page writes saltillo as j (ajko, ijkuak, timotaj)
    drop_saltillo: bool = False  # drop coda h/'/’ after a vowel
    drop_length_marks: bool = True  # a: / aː / macrons -> a
    apostrophe: str = "keep"  # keep | drop  (Amith clitics n', k')


def nahuatl_to_competition(word: str, opt: OrthographyOptions = OrthographyOptions()) -> str:
    """Map one Nahuatl word (any common orthography) to u/k/s convention.

    Case is preserved for the first letter only if it was uppercase.
    """
    if not word:
        return word
    upper_initial = word[0].isupper()
    w = unicodedata.normalize("NFC", word.lower())
    if opt.drop_length_marks:
        w = w.replace(":", "").replace("ː", "")
        w = unicodedata.normalize(
            "NFC", re.sub("[̄̆̀]", "", unicodedata.normalize("NFD", w))
        )
    w = w.replace("ch", "\x01").replace("tz", "\x02")
    if opt.ts_to_tz or opt.tz_to_ts:
        w = w.replace("ts", "\x02")
    w = re.sub(r"c[uü](?=[aeio])", "ku", w)
    w = re.sub(r"q[uü](?=[ao])", "ku", w)
    w = re.sub(rf"(?<=[{_V}])uc(?![{_V}])", "uk", w)
    w = w.replace("kw", "ku")
    w = re.sub(r"qu(?=[eiéí])", "k", w)
    w = re.sub(r"c(?=[eiéí])", "s", w)
    w = w.replace("c", "k").replace("q", "k").replace("z", "s").replace("ç", "s")
    w = re.sub(rf"h[uü](?=[{_V}])", "u", w)
    w = re.sub(rf"(?<=[{_V}])uh", "u", w)
    w = w.replace("w", "u")
    if opt.j_to_h:
        w = w.replace("j", "h")
    elif opt.h_to_j:
        w = re.sub(rf"(?<=[{_V}])h(?![{_V}])", "j", w)
    if opt.drop_saltillo:
        w = re.sub(rf"(?<=[{_V}])[h'’](?![{_V}])", "", w)
    if opt.apostrophe == "drop":
        w = w.replace("'", "").replace("’", "")
    w = w.replace("\x01", "ch").replace("\x02", "ts" if opt.tz_to_ts else "tz")
    if upper_initial and w:
        w = w[0].upper() + w[1:]
    return w


# Heuristic Nahuatl-vs-Spanish token ID (used only when a corpus has no LID tags).
_NAH_MARKERS = re.compile(r"(tl|tz|ts|kw|uh|hu[aeio]|^x|[^s]x|tzin$|tli$|li$|[aeiou]j[^aeiou]|w)")
_SPA_MARKERS = re.compile(r"(ñ|[áéíóú]|ción$|mente$|^(el|la|los|las|que|de|del|y|pero|porque|para|por|con|como|cuando|entonces|bueno|pues|sí|no|ya|más|muy|yo|tú|usted)$)")


def guess_is_nahuatl(token: str, spanish_lexicon: set[str] | None = None) -> bool:
    t = token.lower()
    if spanish_lexicon is not None and t in spanish_lexicon:
        return False
    if _SPA_MARKERS.search(t):
        return False
    return bool(_NAH_MARKERS.search(t)) or spanish_lexicon is not None


def convert_sentence(
    text: str,
    lid_tags: list[str] | None = None,
    spanish_lexicon: set[str] | None = None,
    opt: OrthographyOptions = OrthographyOptions(),
    default_nahuatl: bool = False,
) -> str:
    """Convert the Nahuatl tokens of a sentence; Spanish tokens are untouched.

    ``lid_tags`` (one per whitespace token) take precedence, e.g. Tetelancingo
    ``//nhi``, ``//spa``, ``//adapted-spanish-loan``. Loans are treated as Nahuatl
    only if tagged ``nhi``; adapted loans keep Spanish spelling by default.
    ``default_nahuatl`` (monolingual Nahuatl corpora): every untagged token is Nahuatl unless
    it has Spanish markers, instead of requiring Nahuatl markers.
    """
    toks = text.split()
    out = []
    for i, tok in enumerate(toks):
        m = re.match(r"^([^\w]*)(.*?)([^\w]*)$", tok)
        pre, core, post = m.groups() if m else ("", tok, "")
        if lid_tags is not None and i < len(lid_tags):
            is_nah = "nhi" in lid_tags[i] or "nah" in lid_tags[i]
        elif default_nahuatl:
            is_nah = not _SPA_MARKERS.search(core.lower()) and not (spanish_lexicon and core.lower() in spanish_lexicon)
        else:
            is_nah = guess_is_nahuatl(core, spanish_lexicon)
        out.append(pre + (nahuatl_to_competition(core, opt) if is_nah else core) + post)
    return " ".join(out)


# --------------------------------------------------------------------------------------
# 3. CTC training targets
# --------------------------------------------------------------------------------------

_KEEP_PUNCT = set("'-")  # the scorer keeps apostrophes and hyphens inside tokens


def training_target(text: str, lowercase: bool = True, keep_ellipsis: bool = False) -> str:
    """Text a CTC model should learn to emit.

    Starts from the official normaliser so the model never learns characters the
    scorer strips, then removes remaining ellipses (disfluency marks are rare and
    risky) and any leftover bracket/paren characters.
    """
    t = official_normalize(unicodedata.normalize("NFC", text))
    if not keep_ellipsis:
        t = t.replace("...", "")
    t = t.replace("(", " ").replace(")", " ").replace("[", " ").replace("]", " ")
    t = t.replace("’", "'").replace("‘", "'")
    if lowercase:
        t = t.lower()
    t = " ".join(t.split())
    return t


def postprocess_hypothesis(text: str) -> str:
    """Final cleanup applied to model output before writing submission.csv."""
    t = unicodedata.normalize("NFC", text)
    t = t.replace("▁", " ").replace("<unk>", " ").replace("⁇", " ")
    return " ".join(t.split())
