"""Shared library: official scorer normalizer, reweighted_wer(), orthography mappers (Tetelancingo recipe A, amith_to_competition), dev split and recipe ids.

Source: competition code, originally `src/data/pipeline_lib.py`; logic unchanged (comments scrubbed, paths adapted to this archive).

Shared library for the Spanish-Nahuatl training pipeline.

Contains NO Modal functions - it is imported by the Modal apps in this folder via
`image.add_local_python_source("pipeline_lib")` (Modal only auto-mounts the entrypoint
file, so sibling modules must be added explicitly).

Everything that must be *identical* across preprocessing, training and evaluation lives
here - above all the orthography normalizer and the official scoring normalizer. Keeping
one copy is deliberate: a divergence between the text we train on and the text we score
would look like a model failure for days.

Contents:
  * Volume names / paths / dataset locations
  * The competition's `normalize_text()` (verbatim from the runtime's score.py) + WER
  * The Nahuatl orthography mapper (recipes A and B) -> competition convention
  * Frozen dev split builder (grouped by convo_id, seeded)
  * Run-id / config-snapshot helpers for reproducibility
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import unicodedata
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

# ===========================================================================
# Volumes, mounts, paths
# ===========================================================================
DATA_VOLUME = "nahuatl-data"
CKPT_VOLUME = "nahuatl-ckpts"

DATA_MOUNT = "/data"
CKPT_MOUNT = "/ckpts"

# raw datasets, as written by src/data/ingest_data.py
DEV_DIR = f"{DATA_MOUNT}/nahuatl_dev"
DEV_META = f"{DEV_DIR}/metadata.tsv"
DEV_CLIPS = f"{DEV_DIR}/clips"

TETEL_DIR = f"{DATA_MOUNT}/tetelancingo_nahuatl"
TETEL_META = f"{TETEL_DIR}/corpus.tsv"
TETEL_AUDIO = f"{TETEL_DIR}/audios"

# nhn_Latn/nhq_Latn from facebook/omnilingual-asr-corpus - cross-variety Nahuatl
# pretraining data, closer to azz (Highland Puebla) than Tetelancingo/nhi is. See
# MODAL/ingest_omniasr_corpus.py and the project notes for why these two
# and not nhg (same family as our existing nhi data, no new signal).
CROSSVAR_DIR = f"{DATA_MOUNT}/omniasr_crossvariety"
CROSSVAR_META = f"{CROSSVAR_DIR}/corpus.tsv"
CROSSVAR_AUDIO = f"{CROSSVAR_DIR}/audios"

# Amith/Pugh ASR corpora in Common Voice format (src/data/ingest_amith_corpora.py). `variety`
# is the corpus's own ISO code: nhi rows count toward the scored nhi share; nlv is
# auxiliary (reweighted_wer ignores it, like crossvar).
EXTRA_SOURCES: dict[str, dict] = {
    # native16k: EDA verified 16 kHz mono FLAC and TSV end-start == FLAC length (0.000 s)
    "zongolica_asr": {"dir": f"{DATA_MOUNT}/zongolica_asr", "variety": "nlv", "native16k": True},
    # overlay = Amith's corrected transcripts (ed-2026-08-14) for the same clips, built by
    # src/data/build_zacatlan_overlay.py (id -> transcription; 1,953 rows)
    "zacatlan_asr": {"dir": f"{DATA_MOUNT}/zacatlan_asr", "variety": "nhi",
                     "overlay": "transcription_overlay_2026-08-14.tsv"},
    # Same clips, MDC-published Feb 2026 transcripts only (no Aug-14 overlay): for the
    # "MDC-only data" ablation (the project notes, 2026-10-01).
    "zacatlan_asr_mdc": {"dir": f"{DATA_MOUNT}/zacatlan_asr", "variety": "nhi"},
    # Western Huasteca: built by us from the corpus owner's distribution + 63 transcripts
    # (src/data/ingest_huasteca.py -> src/data/build_huasteca_asr.py --cut). Only train.tsv.
    # native16k: clips were written by our own builder as 16 kHz mono with TSV durations exact
    # -> prepare_data skips the per-file sf.info (cold volume reads are ~15 files/s).
    "huasteca_asr": {"dir": f"{DATA_MOUNT}/huasteca_asr", "variety": "nhw", "native16k": True},
    # OpenSLR 92 Cuetzalan (Highland Puebla = azz): src/data/ingest_openslr92.py::audio ->
    # src/data/build_openslr92_asr.py. Only train.tsv; mapper azz rules (bare n' -> in).
    "openslr92_asr": {"dir": f"{DATA_MOUNT}/openslr92_asr", "variety": "azz",
                      "native16k": True},
    # Common Voice 27.0 Central Puebla Nahuatl (ncx, CC0, read speech), built by
    # MODAL/build_cv_asr.py: native speakers only (self-declared "Aprendiz" learners
    # dropped), silence-trimmed 16 kHz FLAC. premapped: its ILV orthography already matches
    # the target (k/s/u/j/ts, qu=tz=0; EDA/reports/common_voice/report.txt), so the builder
    # only does hygiene and the Amith mapper is skipped. Auxiliary variety (not scored).
    "cv27_ncx_asr": {"dir": f"{DATA_MOUNT}/cv27_ncx_asr", "variety": "ncx",
                     "native16k": True, "premapped": True},
    # Common Voice 27.0 Orizaba Nahuatl (nlv, CC0, 13 speakers, ILV orthography = target) and
    # Western Sierra Puebla (nhi, CC0, 40 clips; SIL Tenango text mapped with recipe A at
    # build time). Same builder as ncx; both are MDC datasets.
    "cv27_nlv_asr": {"dir": f"{DATA_MOUNT}/cv27_nlv_asr", "variety": "nlv",
                     "native16k": True, "premapped": True},
    "cv27_nhi_asr": {"dir": f"{DATA_MOUNT}/cv27_nhi_asr", "variety": "nhi",
                     "native16k": True, "premapped": True},
}

# derived (preprocessed) datasets live under a recipe-hashed folder
DERIVED_ROOT = f"{DATA_MOUNT}/derived"

# training runs
RUNS_ROOT = f"{CKPT_MOUNT}/runs"
# base model weights cached here so reruns don't re-download from HF
HF_CACHE = f"{CKPT_MOUNT}/hf_cache"

TARGET_SR = 16_000  # Whisper's expected sample rate
MAX_TRAIN_SECONDS = 30.0  # Whisper's window; longer clips are DROPPED, never truncated

VARIETIES = ("azz", "nhi", "nhw")


# ===========================================================================
# Official scoring normalizer - copied verbatim from the runtime's score.py.
# Do not "improve" this: it must match the leaderboard byte for byte.
# ===========================================================================
def _lowercase_sentence_initial(match: re.Match) -> str:
    delimiter, first, second = match.group(1), match.group(2), match.group(3)
    if first.isupper() and not (second and second.isupper()):
        first = first.lower()
    return delimiter + first + second


_BRACKETED = re.compile(r"\[[^\]]+\]")
_UNINTELLIGIBLE_PAREN = re.compile(r"\(\?+\)")
_WORD_PAREN = re.compile(r"\(([^()]*)\)")
_PUNCTUATION_OTHER = re.compile('[¿¡";:]+')
_COMMA = re.compile(",+")
_SENTENCE_INITIAL = re.compile(r"(^\s*|[.!?—]\s*)([^\W\d_])([^\W\d_]?)")
_SENTENCE_END = re.compile("[!?]+")
_MULTISPACE = re.compile("  +")


def normalize_text(text: str) -> str:
    """The competition's scoring normalizer (runtime score.py). Verbatim."""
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


def corpus_wer(references: list[str], hypotheses: list[str]) -> float:
    """Corpus-level WER after the official normalizer, matching score.py's jiwer call."""
    import jiwer

    refs = [normalize_text(r) for r in references]
    hyps = [normalize_text(h) for h in hypotheses]
    # jiwer errors on empty references; guard by dropping empty-reference pairs.
    pairs = [(r, h) for r, h in zip(refs, hyps) if r.strip()]
    if not pairs:
        return 0.0
    return float(jiwer.wer([r for r, _ in pairs], [h for _, h in pairs]))


# ===========================================================================
# Orthography mapping -> competition convention
#
# Target (dev convention): k=/k/, s=/s/, u=/w/, j=/h/, affricate `ts`,
# joined orthographic words, Spanish words left in Spanish spelling.
#
# Recipe A (default): map Tetelancingo's `sentence` column (San Miguel Tenango
#   normalized standard: qu/c for /k/, h for /h/, tz) into the target. Keeps that
#   column's JOINED word segmentation, which matches dev.
# Recipe B: use `original_sentence` (spontaneous: already k/j/ts) and only fix
#   hu->u. Right graphemes, but it OVER-SPLITS clitics ("ti panotok" vs "tipanotoc"),
#   which costs WER against dev's joined words.
# ===========================================================================
ORTHO_RECIPE_VERSION = "2026-09-13.1"

_CH_SENTINEL = "\x01"  # protects the /tʃ/ digraph from the h->j rule
_PUNCT_STRIP = " \t\n.,;:!?¿¡\"'()[]{}…"


def _map_nahuatl_word(word: str) -> str:
    """Map one lowercase Nahuatl word from the San Miguel Tenango standard to the
    competition convention. Order matters; see inline notes."""
    w = word
    w = w.replace("tz", "ts")  # affricate: dev uses `ts` (tz=0 in dev)
    w = w.replace("ch", _CH_SENTINEL)  # protect /tʃ/ before any h-rule runs
    w = w.replace("qu", "k")  # quenin -> kenin, quema -> kema
    w = w.replace("hu", "u")  # residual /w/ spelling -> u  (huan -> uan)
    w = re.sub(r"c(?=[ei])", "s", w)  # c before e/i is /s/
    w = w.replace("c", "k")  # all other c (incl. word-final) is /k/: tipanotoc -> tipanotok
    w = w.replace("h", "j")  # remaining h is /h/ -> j  (ohcon -> ojkon)
    w = w.replace("z", "s")
    w = w.replace(_CH_SENTINEL, "ch")
    return w


def _map_word_preserving_case(word: str) -> str:
    was_upper = word[:1].isupper()
    mapped = _map_nahuatl_word(word.lower())
    if was_upper and mapped:
        mapped = mapped[0].upper() + mapped[1:]
    return mapped


def spanish_surface_forms(lid_tokens: str) -> set[str]:
    """Surface forms tagged as Spanish or a named entity in `lid_tokens`.

    These keep Spanish spelling in the reference convention (dev writes "porque",
    "corral", "Santa Cruz" unchanged), so the Nahuatl rules must skip them.
    `adapted-spanish-loan`, `mixed` and `intj` ARE phonologically adapted and DO get
    the Nahuatl rules. Tags are lowercased first because the corpus mixes
    `//NE-Organization` and `//NE-organization`.
    """
    forms: set[str] = set()
    for match in re.finditer(r"(\S+?)//([A-Za-z\-]+)", lid_tokens or ""):
        surface, tag = match.group(1), match.group(2).lower()
        if tag == "spa" or tag.startswith("ne-"):
            cleaned = surface.strip(_PUNCT_STRIP).lower()
            if cleaned:
                forms.add(cleaned)
    return forms


def clean_text(text: str) -> str:
    """Light hygiene applied to every transcript: NFC, strip stray marks, collapse spaces."""
    text = unicodedata.normalize("NFC", str(text))
    text = text.replace("¨", "").replace("´", "")
    return " ".join(text.split())


def to_competition_orthography(
    sentence: str,
    original_sentence: str,
    lid_tokens: str = "",
    recipe: str = "A",
) -> str:
    """Convert one Tetelancingo row to the competition's orthography."""
    if recipe == "B":
        # spontaneous column: graphemes already ~correct, just fix /w/ spelling
        text = clean_text(original_sentence)
        return " ".join(
            _map_word_preserving_case_recipe_b(tok) for tok in text.split() if tok
        )

    text = clean_text(sentence)
    protected = spanish_surface_forms(lid_tokens)
    out: list[str] = []
    for token in text.split():
        core = token.strip(_PUNCT_STRIP).lower()
        if core and core in protected:
            out.append(token)  # Spanish / named entity -> leave exactly as written
        else:
            out.append(_map_word_preserving_case(token))
    return " ".join(out)


def light_ortho_map(text: str) -> str:
    """Public wrapper for the recipe-B light touch mapping (hu->u, tz->ts only), usable
    on any raw Nahuatl text - not just Tetelancingo's `original_sentence` column. Used
    for the nhn/nhq cross-variety pretraining data, which has no lid_tokens column to
    protect Spanish loanwords from the fuller recipe-A remap (c->k/s, h->j, etc would
    likely mangle Spanish function words present in that corpus's transcripts)."""
    return " ".join(_map_word_preserving_case_recipe_b(tok) for tok in text.split() if tok)


def _map_word_preserving_case_recipe_b(word: str) -> str:
    was_upper = word[:1].isupper()
    mapped = word.lower().replace("tz", "ts").replace("hu", "u")
    if was_upper and mapped:
        mapped = mapped[0].upper() + mapped[1:]
    return mapped


# ===========================================================================
# Amith transcription convention -> competition orthography
#
# Used by every Amith-derived corpus (Tequila-Zongolica, Zacatlán-Tepetzintla, Western
# Huasteca, OpenSLR 92 needs extra rules). Convention per his
# 02_Transcription-conventions doc + measured on the Zongolica ASR dataset (2026-09-29):
#   `:` vowel length        -> dropped (dev never writes length)
#   `w`, `hu`+V             -> `u`      (wa:n -> uan, kwali -> kuali)
#   `h` (not in `ch`)       -> `j`      (ihkó:n -> ijkón, nohkia -> nojkia)
#   `*span**` Spanish words -> kept in Spanish spelling, markers removed; a starred token
#                              that carries `:` is a hybrid loan verb (o:nikpensa:roh) and
#                              gets the Nahuatl rules
#   `word...` / `...word`   -> dropped (truncated fragment; Pugh's `normalized` does this too)
#   `[...]`                 -> dropped (inaudible); `a:x[a:n]` -> letters kept
#   mm/ah/eh/ahá/ehé/nn     -> dropped (dev transcribes almost no fillers; `este` is kept)
#   capitalised mid-sentence words without `:` -> proper nouns, left as written
#   stress accents (ihkó:n) -> KEPT: dev azz writes `ijkón` (21x) / `nojón`
#   word-final -owa(h)      -> -oa(j)  (kihtowa -> kijtoa, as dev writes it)
#   b' (Tepetzintla)        -> kw -> ku (b'ali -> kuali); n'/t'/k' elisions expanded
# Coverage numbers per version: the project notes.
# ===========================================================================
AMITH_ORTHO_VERSION = "2026-09-30.5"  # .5: azz-only bare n' -> in (OpenSLR 92); others as .4
#                                        .2: -owa -> -oa, w->u in hybrid loans
#                                        .3: b' -> kw (Tepetzintla), apostrophe expansion
#                                        .4: nhw-only rules (-sej->-sen, final j, lowercase);
#                                            nlv/nhi output byte-identical to .3

AMITH_FILLERS = {"mm", "mmm", "mmmm", "nn", "ah", "eh", "ahá", "aha", "ehé", "ajá", "m", "hm"}
# apostrophes are NOT dropped here: Nahuatl words expand them (_amith_expand_apostrophes),
# Spanish words / proper nouns strip them in amith_to_competition
_AMITH_DROP_CHARS = str.maketrans({c: None for c in "\"$|{}>`´"})
_AMITH_DROP_PUNCT = str.maketrans({c: None for c in "\"$|{}>`´'’"})  # lead/trail punctuation
_LEAD_PUNCT = "¿¡(\"'"
_TRAIL_PUNCT = ".,;:!?)\"'"


def unquote_tsv_field(value: str) -> str:
    """Undo CSV-style quoting in fields read with quoting=QUOTE_NONE (csv.QUOTE_NONE keeps
    row alignment in these TSVs; the default parser merges 2 rows on stray quotes)."""
    if len(value) >= 2 and value.startswith('"') and value.endswith('"'):
        value = value[1:-1].replace('""', '"')
    return value


def _amith_verb_ending(word: str) -> str:
    """Dev writes the -owa verb class as -oa/-oaj (kijtoa, nechpoloa, kinecesitaroa: 26 of
    33 nhi hits); Amith writes -owa (kihtowa -> kijtoua). Word-final only, so nouan /
    takouan / youal keep their u."""
    return re.sub(r"oua(j?)$", r"oa\1", word)


def _amith_expand_apostrophes(w: str) -> str:
    """Elision marks -> full prefixes, per Pugh's create_asr_dataset.replace_apostrophes
    (Zacatlán ASR code/): n'mati -> nimati, t'tla:li:ka:n -> titlalikan, k'wi:ka -> kiwika,
    se:k'mati -> sekmati. Any other apostrophe is just removed."""
    w = w.replace("sek'", "sek").replace("n'", "ni").replace("t'", "ti")
    w = w.replace("'k", "k").replace("k'", "ki")
    return w.replace("'", "").replace("’", "")


def _amith_map_word(word: str) -> str:
    """Nahuatl rules on one lowercase core word (no punctuation)."""
    w = word.replace(":", "")
    # Tepetzintla implosive b' is the local reflex of *kw (corpus documentation: kib'a =
    # kikwa). Dev has no b' at all and writes the cognates with ku (kuali), so b' -> kw.
    w = w.replace("b'", "kw").replace("b’", "kw")
    w = _amith_expand_apostrophes(w).replace("tz", "ts")
    w = re.sub(r"hu(?=[aeiouáéíóú])", "u", w)
    w = w.replace("w", "u")
    w = w.replace("ch", _CH_SENTINEL).replace("h", "j").replace(_CH_SENTINEL, "ch")
    return _amith_verb_ending(w)


# Western Huasteca (nhw) spelling in the dev set differs from Amith's in three measured ways
# (2026-09-30, rules chosen on dev-train nhw tokens, confirmed on held-out dev-val):
#   * future plural -sej -> -sen   (dev: tikchiuasen, tiasen; Amith: tikijtosej, yasej)
#   * word-final j (Amith's final h) is mostly NOT written: final-j 26/1000 words in dev nhw vs
#     176/1000 in mapped Huasteca. Dropping it everywhere loses plurals, so keep it only on
#     plural endings -mej/-kej/-ij (siuamej, miakej, ouij): val coverage 71.4 % -> 72.9 %,
#     j/no-j "twin" errors 2.2 % -> 0.8 %
#   * all lowercase, no stress accents on Nahuatl words (dev nhw: 0 capitalised words,
#     accents only on Spanish words like más/película)
_NHW_KEEP_FINAL_J = re.compile(r"(mej|kej|ij)$")
_ACUTE = str.maketrans("áéíóú", "aeiou")


def _nhw_word(word: str) -> str:
    w = word.translate(_ACUTE)
    w = re.sub(r"sej$", "sen", w)
    if re.search(r"[aeiou]j$", w) and not _NHW_KEEP_FINAL_J.search(w):
        w = w[:-1]
    return w


def amith_to_competition(text: str, variety: str | None = None) -> str:
    """Map one Amith-convention transcript to the competition orthography.

    `variety="nhw"` adds the Western Huasteca dev-set conventions (see _nhw_word) and
    lowercases the output; other varieties are unaffected."""
    text = clean_text(unquote_tsv_field(text or ""))
    text = re.sub(r"\[\s*(\.\.\.|…)\s*\]", " ", text)
    text = text.replace("*,*", ",").replace("-", " ")
    raw_tokens = text.split()

    # Which tokens sit inside a *Spanish** span. An opening `*` whose span never closes
    # (129 rows in Zongolica) only protects its own token.
    spanish = [False] * len(raw_tokens)
    i = 0
    while i < len(raw_tokens):
        tok = raw_tokens[i]
        if tok.lstrip(_LEAD_PUNCT).startswith("*") and not tok.lstrip(_LEAD_PUNCT).startswith("**"):
            end = next((k for k in range(i, len(raw_tokens)) if "**" in raw_tokens[k]), None)
            for k in range(i, (end if end is not None else i) + 1):
                spanish[k] = True
            i = (end if end is not None else i) + 1
            continue
        i += 1

    out: list[str] = []
    sentence_start = True
    for tok, is_spanish in zip(raw_tokens, spanish):
        ends_sentence = tok.rstrip("*\"'").endswith((".", "?", "!")) and not tok.endswith("...")
        core = tok.replace("*", "")
        if variety == "azz":
            # Cuetzalan (OpenSLR 92) writes the article as a bare elided `n'` (32k tokens);
            # dev azz writes `in` (26 dev-train hits, 0 bare `n`). Without this the
            # trailing-apostrophe strip below leaves 33.6k meaningless `n` tokens.
            bare = core.strip(".,;:!?¿¡\"")
            if bare.lower() in ("n'", "n’"):
                core = core.replace(bare, ("I" if bare[0] == "N" else "i") + "n")
        lead = ""
        while core and core[0] in _LEAD_PUNCT:
            lead, core = lead + core[0], core[1:]
        trail = ""
        while core and core[-1] in _TRAIL_PUNCT and not core.endswith(("...", "…")):
            core, trail = core[:-1], core[-1] + trail
        truncated = ".." in core or "…" in core or ".." in tok
        core = core.replace("[", "").replace("]", "").translate(_AMITH_DROP_CHARS)
        if not core or truncated or core.lower().replace(":", "") in AMITH_FILLERS:
            sentence_start = sentence_start or ends_sentence
            continue
        # Amith writes proper nouns / Spanish in Spanish spelling, which never has `w` or a
        # Nahuatl word-final `h`: those mark a Nahuatl word that just follows a comma.
        is_proper = (core[:1].isupper() and not sentence_start and ":" not in core
                     and "w" not in core.lower() and not core.lower().endswith("h")
                     and "'" not in core)
        if (is_spanish and ":" not in core and "w" not in core.lower()) or is_proper:
            mapped = core.replace(":", "").replace("'", "").replace("’", "")
        elif is_spanish:
            # hybrid loan verb/noun (o:nikpensa:roh, servi:rowa, i:hermano): Spanish stem
            # keeps its spelling; length marks go, w->u, Nahuatl word-final h->j, -owa->-oa
            # (dev: kinecesitaroa, nechcobraroaj)
            mapped = core.replace(":", "").replace("'", "").replace("’", "").replace("w", "u")
            mapped = _amith_verb_ending(re.sub(r"h$", "j", mapped))
        else:
            mapped = _amith_map_word(core.lower())
            if variety == "nhw":
                mapped = _nhw_word(mapped)
            if core[:1].isupper() and mapped:
                mapped = mapped[0].upper() + mapped[1:]
        trail = trail.replace(":", "").replace(";", ",")
        out.append(lead.translate(_AMITH_DROP_PUNCT) + mapped + trail.translate(_AMITH_DROP_PUNCT))
        sentence_start = ends_sentence
    result = " ".join(out).strip()
    if variety == "nhw":
        result = result.lower().replace("¿", "").replace("¡", "")
        result = " ".join(result.split())
    return result


def parse_extra_sources(spec: str) -> dict[str, float]:
    """'zongolica_asr:16,zacatlan_asr:14' -> {'zongolica_asr': 16.0, ...}. Shared by the
    prepare_data and train entrypoints so both derive the same recipe id."""
    out: dict[str, float] = {}
    for part in (spec or "").split(","):
        if not part.strip():
            continue
        name, _, hours = part.partition(":")
        name = name.strip()
        if name not in EXTRA_SOURCES:
            raise ValueError(f"unknown extra source {name!r}; choose from {sorted(EXTRA_SOURCES)}")
        out[name] = float(hours or 1e9)
    return dict(sorted(out.items()))


def load_amith_cv_rows(
    name: str,
    max_hours: float,
    seed: int | None = None,
    max_seconds: float = MAX_TRAIN_SECONDS,
    root: str | None = None,
) -> tuple[list[dict], dict]:
    """Rows from an EXTRA_SOURCES corpus: all splits (train/dev/test are all training data
    for us - we validate on the competition dev set), text mapped via amith_to_competition,
    clips > max_seconds and filler-only rows dropped, then a seeded shuffle truncated at
    `max_hours`. Returns (rows, stats); `audio` is the SOURCE path (prepare_data converts).
    Duration comes from the TSV (end - start matches the FLAC to 0.000 s, checked in EDA).
    """
    import csv
    import random

    seed = SPLIT_SEED if seed is None else seed
    spec = EXTRA_SOURCES[name]
    base = Path(root or spec["dir"])
    rows: list[dict] = []
    seen: set[str] = set()
    stats = {"total": 0, "dropped_empty": 0, "dropped_long": 0, "dropped_bad_time": 0,
             "dropped_duplicate_id": 0, "overlay_applied": 0}
    overlay: dict[str, str] = {}
    if spec.get("overlay") and (base / spec["overlay"]).exists():
        with (base / spec["overlay"]).open(encoding="utf-8", newline="") as handle:
            for rec in csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE):
                overlay[rec["id"]] = rec["transcription"]
    elif spec.get("overlay"):
        log(f"[WARN] {name}: overlay {base / spec['overlay']} not found -> using the corpus's own "
            "transcripts (TRAINING.md step 1i); the recipe id does not change")
    if not any((base / f"{split}.tsv").exists() for split in ("train", "dev", "test")):
        raise SystemExit(f"extra source {name}: no train/dev/test.tsv under {base}; "
                         "build it first (TRAINING.md step 1)")
    for split in ("train", "dev", "test"):
        path = base / f"{split}.tsv"
        if not path.exists():
            continue
        with path.open(encoding="utf-8", newline="") as handle:
            for rec in csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE):
                stats["total"] += 1
                # Zongolica: 9 segments are listed under BOTH speakers with one shared
                # clip file (same id/time/text) - keep the first.
                if rec["id"] in seen:
                    stats["dropped_duplicate_id"] += 1
                    continue
                seen.add(rec["id"])
                try:
                    duration = float(rec["end"]) - float(rec["start"])
                except (TypeError, ValueError):
                    stats["dropped_bad_time"] += 1
                    continue
                if duration > max_seconds:
                    stats["dropped_long"] += 1
                    continue
                raw_text = rec["transcription"]
                if rec["id"] in overlay:
                    raw_text = overlay[rec["id"]]
                    stats["overlay_applied"] += 1
                if spec.get("premapped"):
                    text = clean_text(raw_text)
                else:
                    text = amith_to_competition(raw_text, variety=spec["variety"])
                if not text.strip():
                    stats["dropped_empty"] += 1
                    continue
                recording = rec["original_transcription_file"].rsplit("/", 1)[-1]
                # Zongolica: `audio_path` = "clips/<id>.flac"; Zacatlán: `audio` = "<id>.flac"
                rel_audio = rec.get("audio_path") or f"clips/{rec['audio']}"
                rows.append({
                    "id": f"{name}/{rec['id']}",
                    "audio": str(base / rel_audio),
                    "text": text,
                    "source": name,
                    "variety": spec["variety"],
                    "speaker": rec["speaker"],
                    "duration": round(duration, 3),
                    "genre": (re.sub(r"^\d+_(?:T\d+-ed_)?", "", recording).split("_") + ["", ""])[1],
                    "recording": recording,
                })
    random.Random(f"{seed}:{name}").shuffle(rows)
    kept, hours = [], 0.0
    for row in rows:
        if hours >= max_hours:
            break
        kept.append(row)
        hours += row["duration"] / 3600
    stats.update({"eligible": len(rows), "kept": len(kept), "kept_hours": round(hours, 2)})
    return kept, stats


# ===========================================================================
# Orthography diagnostics - confirm the mapper actually hit the target before
# any GPU time is spent.
# ===========================================================================
ORTHO_PROBES = {
    "/k/": {"k": r"k", "qu": r"qu", "c[aou]": r"c[aou]"},
    "/w/": {"u": r"u", "hu": r"hu", "w": r"w"},
    "/s/": {"s": r"s", "z": r"z", "c[ei]": r"c[ei]"},
    "/h/": {"j": r"j", "h(not hu)": r"h(?!u)"},
    "affr": {"ts": r"ts", "tz": r"tz"},
}


def ortho_fingerprint(texts: list[str]) -> dict[str, dict[str, float]]:
    """Occurrences per 1000 characters of each competing grapheme."""
    joined = " ".join(texts).lower()
    n = max(1, len(joined))
    return {
        sound: {
            label: 1000.0 * len(re.findall(pattern, joined)) / n
            for label, pattern in variants.items()
        }
        for sound, variants in ORTHO_PROBES.items()
    }


def format_fingerprint(name: str, texts: list[str]) -> str:
    lines = [f"  {name}  (per 1000 chars)"]
    for sound, variants in ortho_fingerprint(texts).items():
        parts = "   ".join(f"{lbl}={rate:6.2f}" for lbl, rate in variants.items())
        lines.append(f"    {sound:5s} {parts}")
    return "\n".join(lines)


# ===========================================================================
# Frozen dev split (grouped by conversation, seeded, written to JSON)
#
# Tetelancingo is nhi-only but ~85% of dev/test is azz+nhw, and dev is the only
# labeled azz/nhw audio we have - so part of dev must be training data. Splitting
# by convo_id (never by clip) keeps conversations and speakers from leaking.
# nhi's single conversation goes entirely to VAL, since Tetelancingo already
# supplies plenty of nhi training audio.
# ===========================================================================
VAL_CONVOS_PER_VARIETY: dict[str, int | str] = {"azz": 5, "nhw": 1, "nhi": "all"}
SPLIT_SEED = 20260913


def build_dev_split(
    convo_to_variety: dict[str, str],
    seed: int = SPLIT_SEED,
    val_per_variety: dict[str, int | str] | None = None,
) -> dict[str, list[str]]:
    """Return {"train": [convo_id, ...], "val": [...]} - deterministic for a given seed."""
    import random

    plan = val_per_variety or VAL_CONVOS_PER_VARIETY
    by_variety: dict[str, list[str]] = {}
    for convo, variety in convo_to_variety.items():
        by_variety.setdefault(variety, []).append(convo)

    train: list[str] = []
    val: list[str] = []
    for variety in sorted(by_variety):
        convos = sorted(by_variety[variety])  # sort first => stable regardless of dict order
        random.Random(f"{seed}:{variety}").shuffle(convos)
        want = plan.get(variety, 0)
        n_val = len(convos) if want == "all" else min(int(want), len(convos))
        val.extend(convos[:n_val])
        train.extend(convos[n_val:])
    return {"train": sorted(train), "val": sorted(val)}


# ---------------------------------------------------------------------------
# Speaker-disjoint diagnostic split (2026-09-21)
#
# build_dev_split() splits by convo_id, which is NOT speaker-disjoint for azz: every one
# of azz's 17 conversations is a genuine two-speaker dialogue with turns from BOTH
# speakers 9 and 20 interleaved throughout (verified directly against metadata.tsv - no
# azz conversation has a single speaker). So azz's measured val WER has always mixed in
# voices the model trained on, even though the conversation-level split looked clean.
# nhw is worse: it has only ONE speaker (40) total, so no split of nhw can ever be
# speaker-disjoint - held out for good in build_speaker_disjoint_split below.
#
# This does NOT replace build_dev_split for training (still convo-based, still used for
# nhw/nhi) - it is a SEPARATE diagnostic split, used only to measure how much of the azz
# number is voice memorization vs real generalization. See
# the project notes for the discovery and the project notes
# for the experiment this feeds.
# ---------------------------------------------------------------------------
def build_speaker_disjoint_split(
    rows: list[dict],
    heldout_speaker: dict[str, str],
) -> dict[str, list[str]]:
    """Split dev CLIP ids (not convo ids) by speaker for the given varieties.

    `heldout_speaker` maps variety -> the speaker id (as a string) to hold out entirely
    for validation; every other speaker of that variety goes to train. Varieties not
    listed in `heldout_speaker` are left alone (caller should fall back to
    build_dev_split's convo-based val set for them).

    `rows` must have "id" (clip id), "variety", "speaker" keys (dev.jsonl / dev metadata
    rows, not yet split).
    """
    train_ids: list[str] = []
    val_ids: list[str] = []
    for row in rows:
        variety = row["variety"]
        if variety not in heldout_speaker:
            continue  # caller handles this variety via the normal convo split
        if str(row["speaker"]) == str(heldout_speaker[variety]):
            val_ids.append(row["id"])
        else:
            train_ids.append(row["id"])
    return {"train": sorted(train_ids), "val": sorted(val_ids)}


# ===========================================================================
# Reproducibility: recipe ids, run ids, config snapshots
# ===========================================================================
def stable_hash(payload: dict, length: int = 10) -> str:
    """Deterministic short hash of a JSON-serializable dict."""
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:length]


@dataclass
class DataRecipe:
    """Everything that determines the content of a derived dataset."""

    ortho_recipe: str = "A"
    ortho_version: str = ORTHO_RECIPE_VERSION
    sample_rate: int = TARGET_SR
    max_train_seconds: float = MAX_TRAIN_SECONDS
    split_seed: int = SPLIT_SEED
    val_per_variety: dict = field(default_factory=lambda: dict(VAL_CONVOS_PER_VARIETY))
    dev_train_repeat: int = 3  # DEPRECATED fallback: used only if dev_train_repeat_per_variety
    # is not set. A single global multiplier cannot balance azz/nhw simultaneously, since
    # they have different base clip counts (119 vs 68) but need similar target shares - see
    # the project notes' train/test variety mismatch section (submission 1
    # trained 83% nhi / 6% nhw while test is 34%/36%). Solved via src/data/solve_variety_balance.py:
    # azz_repeat=20, nhw_repeat=42 gets train-set variety shares to within 0.003 of the true
    # test mix (azz 30.4%, nhi 33.7%, nhw 35.9%). nhi has no repeat (Tetelancingo, fixed size).
    dev_train_repeat_per_variety: dict = field(
        default_factory=lambda: {"azz": 20, "nhw": 42}
    )
    use_tetel_splits: tuple = ("train", "test")  # both are training material for us
    drop_empty_text: bool = True
    # Diagnostic speaker-disjoint override: {variety: heldout_speaker_id}. When set for a
    # variety, that variety's train/val membership is decided by build_speaker_disjoint_split
    # (speaker id, crossing convo boundaries) INSTEAD OF build_dev_split's convo-based
    # val_per_variety plan. Empty by default (normal convo-based split for every variety).
    # See the project notes - azz's 17 conversations all mix speakers 9+20
    # together, so no convo-based split can ever be azz-speaker-disjoint; this is the only
    # way to measure a genuinely held-out azz speaker's WER.
    heldout_speaker: dict = field(default_factory=dict)
    # Audio augmentation for oversampled dev-train varieties (azz/nhw). Default oversampling
    # (dev_train_repeat_per_variety=20x/42x) writes the SAME audio file path repeat times -
    # the model sees byte-identical acoustic input on every repeat, only the text label is
    # unchanged too, so all the "extra" training signal is really just more gradient steps on
    # identical examples, not more acoustic variety. When augment_repeats=True, all but one
    # of the N repeats get a speed-perturbed (+ optionally pitch-shifted) copy instead of the
    # original - same oversampling RATIO, but each copy is acoustically distinct. See
    # the project notes for the experiment this enables.
    augment_repeats: bool = False
    augment_speed_range: tuple = (0.9, 1.1)  # librosa.effects.time_stretch rate range
    augment_pitch_semitones: float = 2.0  # +/- semitones, librosa.effects.pitch_shift
    augment_seed: int = 20260921
    # Cross-variety Nahuatl pretraining data (nhn/nhq from facebook/omnilingual-asr-corpus,
    # see CROSSVAR_* paths above). 0 = disabled (default, unaffected). >0 = include up to
    # that many rows (random subsample, seeded) as EXTRA training rows tagged
    # variety="crossvar" - excluded from azz/nhi/nhw balance accounting since it isn't one
    # of the scored varieties, just auxiliary phonology signal.
    crossvar_max_rows: int = 0
    # Extra Amith/Pugh Common-Voice-format corpora (see EXTRA_SOURCES): {name: max_hours}.
    # Empty = disabled. Empty is also left OUT of the hash, so adding this field did not
    # change any existing recipe id.
    extra_sources: dict = field(default_factory=dict)
    # FINAL-MODEL recipes only: every dev clip (dev-train AND dev-val) also goes to train,
    # with the usual per-variety repeats (nhi falls back to dev_train_repeat). val.jsonl is
    # still written (same 142 clips) for sanity monitoring, but it is no longer held out.
    # False is left OUT of the hash (existing recipe ids unchanged).
    dev_all_train: bool = False

    @property
    def recipe_id(self) -> str:
        payload = asdict(self)
        if not payload["dev_all_train"]:
            payload.pop("dev_all_train")
        if not payload["extra_sources"]:
            payload.pop("extra_sources")
        else:
            payload["amith_ortho_version"] = AMITH_ORTHO_VERSION
            # source specs (variety, overlay file) change the text -> part of the identity
            payload["extra_source_specs"] = {
                name: {k: v for k, v in EXTRA_SOURCES[name].items()
                       if k not in ("dir", "native16k")}  # native16k = speed hint only
                for name in sorted(payload["extra_sources"])
            }
        return f"recipe_{stable_hash(payload, 8)}"

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["recipe_id"] = self.recipe_id
        return payload


def code_fingerprint(modal_dir: Path | str) -> str:
    """sha256 over the pipeline's .py sources.

    This repo is not a git repository, so a commit SHA is unavailable; hashing the
    source is the reproducibility anchor. Must be computed LOCALLY (the container only
    receives the entrypoint plus added modules) and passed into the remote function.
    """
    directory = Path(modal_dir)
    digest = hashlib.sha256()
    for path in sorted(directory.glob("*.py")):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def git_sha(repo_dir: Path | str) -> str:
    """Short git SHA, or "nogit" when the directory isn't a git repository."""
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return result.stdout.strip() if result.returncode == 0 else "nogit"
    except Exception:  # noqa: BLE001
        return "nogit"


def make_run_id(config: dict) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"{stamp}_{stable_hash(config, 6)}"


def installed_versions(packages: list[str]) -> dict[str, str]:
    """Resolved versions of the packages actually present in the container."""
    from importlib.metadata import PackageNotFoundError, version

    out: dict[str, str] = {}
    for name in packages:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = "MISSING"
    return out


# ===========================================================================
# Manifest helpers
# ===========================================================================
def write_jsonl(path: Path | str, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path | str) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path | str, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )


def append_jsonl(path: Path | str, row: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


# ===========================================================================
# Inference helpers (shared by train.py's periodic eval and evaluate.py).
# torch/soundfile are imported lazily so the lighter prepare_data image, which
# has no torch, can still import this module.
# ===========================================================================
def augment_audio(audio, rng, speed_range: tuple = (0.9, 1.1), pitch_semitones: float = 2.0):
    """Return a speed-perturbed + pitch-shifted copy of a 16 kHz mono float32 array.

    Both effects are drawn from `rng` (a random.Random or numpy Generator with .uniform),
    so calls are reproducible given a seeded rng. Uses librosa (already a pipeline
    dependency for resampling) rather than adding a new audio-augmentation library -
    time_stretch changes duration (which is fine for training: the transcript doesn't
    change), pitch_shift keeps duration fixed.
    """
    import librosa

    speed = rng.uniform(*speed_range)
    semitones = rng.uniform(-pitch_semitones, pitch_semitones)
    stretched = librosa.effects.time_stretch(audio, rate=speed)
    shifted = librosa.effects.pitch_shift(stretched, sr=TARGET_SR, n_steps=semitones)
    return shifted


def load_wav16(path: str):
    """Read a 16 kHz mono wav written by prepare_data into float32 in [-1, 1]."""
    import numpy as np
    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != TARGET_SR:  # prepare_data should prevent this; guard anyway
        import librosa

        audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)
    return np.asarray(audio, dtype="float32")


def chunk_audio(audio, window_seconds: float = 30.0) -> list:
    """Split audio into <=30 s windows.

    Whisper only sees 30 s at a time, so long val clips must be chunked or the tail is
    silently truncated and WER looks far worse than it is. 13.4% of dev clips exceed 30 s.
    No overlap, to avoid duplicated words at the seams.
    """
    limit = int(window_seconds * TARGET_SR)
    if len(audio) <= limit:
        return [audio]
    return [audio[i : i + limit] for i in range(0, len(audio), limit)]


def transcribe_rows(
    model,
    processor,
    rows: list[dict],
    device: str = "cuda",
    batch_size: int = 8,
    max_new_tokens: int = 220,
    num_beams: int = 1,
    language: str = "es",
    progress_every: int = 0,
) -> list[str]:
    """Greedy/beam transcription of manifest rows, chunking anything over 30 s.

    `language="es"` because Whisper has no Nahuatl token and Spanish is the closest
    phonotactic match (also what the submission's asr.py uses).
    """
    import torch

    feature_extractor = processor.feature_extractor
    tokenizer = processor.tokenizer

    # Flatten to chunks, remembering which row each chunk came from.
    flat: list[tuple[int, object]] = []
    for index, row in enumerate(rows):
        for piece in chunk_audio(load_wav16(row["audio"])):
            flat.append((index, piece))

    pieces: list[list[str]] = [[] for _ in rows]
    was_training = model.training
    model.eval()
    use_amp = device.startswith("cuda")

    for start in range(0, len(flat), batch_size):
        batch = flat[start : start + batch_size]
        features = feature_extractor(
            [audio for _, audio in batch],
            sampling_rate=TARGET_SR,
            return_tensors="pt",
        ).input_features.to(device)
        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                generated = model.generate(
                    input_features=features,
                    max_new_tokens=max_new_tokens,
                    num_beams=num_beams,
                    language=language,
                    task="transcribe",
                )
        decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
        for (row_index, _), text in zip(batch, decoded):
            pieces[row_index].append(text.strip())
        if progress_every and (start // batch_size) % progress_every == 0:
            print(f"    transcribed {min(start + batch_size, len(flat))}/{len(flat)} chunks")

    if was_training:
        model.train()
    return [" ".join(part for part in row_pieces if part).strip() for row_pieces in pieces]


def wer_breakdown(rows: list[dict], hypotheses: list[str]) -> dict:
    """Overall WER plus per-variety and per-source breakdowns.

    The per-variety split is the number that matters most: Tetelancingo only covers `nhi`,
    so `azz`/`nhw` WER shows whether the model generalizes past the training variety.
    """
    references = [row["text"] for row in rows]
    result: dict = {"overall": corpus_wer(references, hypotheses), "n": len(rows)}

    for key in ("variety", "source"):
        groups: dict[str, list[int]] = {}
        for index, row in enumerate(rows):
            groups.setdefault(str(row.get(key, "?")), []).append(index)
        result[f"by_{key}"] = {
            name: {
                "wer": corpus_wer([references[i] for i in idx], [hypotheses[i] for i in idx]),
                "n": len(idx),
            }
            for name, idx in sorted(groups.items())
        }
    return result


def format_breakdown(breakdown: dict) -> str:
    lines = [f"  overall WER = {breakdown['overall']:.4f}  (n={breakdown['n']})"]
    for key in ("by_variety", "by_source"):
        if key not in breakdown:
            continue
        lines.append(f"  {key}:")
        for name, entry in breakdown[key].items():
            lines.append(f"    {name:6s} WER = {entry['wer']:.4f}  (n={entry['n']})")
    return "\n".join(lines)


# ===========================================================================
# Logging
#
# Modal streams container stdout, but Python buffers it - without flush=True a
# detached run looks hung for minutes at a time. Each log line also carries elapsed
# time so we can tell progress from a stall when polling logs.
# ===========================================================================
import time as _time

_PROCESS_START = _time.monotonic()


def log(message: str) -> None:
    """Timestamped, flushed log line. Use everywhere in Modal functions."""
    elapsed = _time.monotonic() - _PROCESS_START
    print(f"[{int(elapsed // 60):3d}m{elapsed % 60:04.1f}s] {message}", flush=True)


def elapsed_seconds() -> float:
    return _time.monotonic() - _PROCESS_START


def format_eta(done: int, total: int, elapsed: float) -> str:
    """'12.3% | 45/365 | 1.2 it/s | ETA 4m20s' - so a stall is obvious in the logs."""
    if done <= 0:
        return f"0/{total}"
    rate = done / max(elapsed, 1e-6)
    remaining = (total - done) / rate if rate > 0 else 0.0
    return (
        f"{100.0 * done / max(total, 1):.1f}% | {done}/{total} | "
        f"{rate:.2f} it/s | ETA {int(remaining // 60)}m{int(remaining % 60):02d}s"
    )


def gpu_memory_summary() -> str:
    """Peak/current GPU memory - tells us whether batch size has headroom."""
    try:
        import torch

        if not torch.cuda.is_available():
            return "cuda unavailable"
        allocated = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        peak = torch.cuda.max_memory_allocated() / 1e9
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        return (
            f"gpu mem: alloc={allocated:.1f}GB reserved={reserved:.1f}GB "
            f"peak={peak:.1f}GB / {total:.0f}GB"
        )
    except Exception as exc:  # noqa: BLE001
        return f"gpu mem unavailable ({type(exc).__name__})"


# ===========================================================================
# Distribution-weighted WER.
#
# Hard lesson from submission 1: our val slice scored 0.5384 but the leaderboard
# gave 0.6678. WER is corpus-level (weighted by reference WORD COUNT), and the val
# slice held 61.2% nhi words while the true distribution is only 33.7% nhi - so it
# over-weighted our strongest variety. Reweighting to the true mix predicted 0.5876,
# accounting for ~0.049 of the 0.129 gap (the rest is speaker leakage).
#
# ALWAYS report reweighted WER alongside raw val WER, or the headline number lies.
# ===========================================================================

# Reference-word share per variety, measured on the FULL dev set (best available
# proxy for the test distribution). See EDA + the submission-1 post-mortem.
TRUE_VARIETY_WORD_SHARE = {"azz": 0.304, "nhi": 0.337, "nhw": 0.359}


def reweighted_wer(
    breakdown: dict, shares: dict[str, float] | None = None
) -> dict:
    """Re-mix per-variety WERs to the true variety distribution.

    `breakdown` is the output of `wer_breakdown()`. Returns the estimate plus the
    per-variety shares actually observed, so the skew is visible rather than implied.
    """
    target = shares or TRUE_VARIETY_WORD_SHARE
    by_variety = breakdown.get("by_variety", {})

    covered = {v: w for v, w in target.items() if v in by_variety}
    if not covered:
        return {"reweighted_wer": None, "note": "no overlapping varieties"}

    total = sum(covered.values())
    estimate = sum(by_variety[v]["wer"] * w / total for v, w in covered.items())
    return {
        "reweighted_wer": estimate,
        "raw_wer": breakdown.get("overall"),
        "delta_vs_raw": estimate - breakdown.get("overall", estimate),
        "target_shares": covered,
        "missing_varieties": sorted(set(target) - set(covered)),
    }


def variety_word_shares(rows: list[dict]) -> dict[str, float]:
    """Actual reference-word share per variety in a row set - reveals slice skew."""
    counts: dict[str, int] = {}
    for row in rows:
        words = len(normalize_text(row.get("text", "")).split())
        counts[str(row.get("variety", "?"))] = counts.get(str(row.get("variety", "?")), 0) + words
    total = max(1, sum(counts.values()))
    return {v: n / total for v, n in sorted(counts.items())}


def format_reweighted(breakdown: dict, rows: list[dict]) -> str:
    """Human-readable comparison of raw vs distribution-corrected WER."""
    info = reweighted_wer(breakdown)
    actual = variety_word_shares(rows)
    lines = [
        f"  raw val WER            = {breakdown.get('overall', float('nan')):.4f}",
        f"  reweighted (true mix)  = {info['reweighted_wer']:.4f}"
        if info.get("reweighted_wer") is not None
        else "  reweighted             = n/a",
        "  variety word-share  (this slice -> true):",
    ]
    for variety in sorted(set(actual) | set(TRUE_VARIETY_WORD_SHARE)):
        mine = actual.get(variety, 0.0)
        true = TRUE_VARIETY_WORD_SHARE.get(variety, 0.0)
        flag = "  <-- SKEWED" if abs(mine - true) > 0.10 else ""
        lines.append(f"    {variety}: {100 * mine:5.1f}% -> {100 * true:5.1f}%{flag}")
    if info.get("missing_varieties"):
        lines.append(f"  WARNING varieties absent from this slice: {info['missing_varieties']}")
    return "\n".join(lines)
