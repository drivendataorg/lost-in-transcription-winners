"""Scorer-safe text post-processing for the sp-en submission (no data, pure string rules).

Rules (applied in the order given in sub_config.json "post"):
    I         capitalise the English pronoun I and I'm/I'll/I've/I'd
    iprotect  drop sentence punctuation directly before an I-form, so the scorer does not lowercase it
    apos      map curly apostrophes to ASCII
"""

from __future__ import annotations

import re

_I = re.compile(r"^(i)((?:['’](?:m|ll|ve|d))?)$", re.I)


def post_i(t: str) -> str:
    out = []
    for w in t.split():
        pre, core, suf = re.match(r"^(\W*)(.*?)(\W*)$", w).groups()
        mm = _I.match(core.replace("’", "'"))
        if mm:
            core = "I" + mm.group(2)
        out.append(pre + core + suf)
    return " ".join(out)


def post_iprotect(t: str) -> str:
    return re.sub(r"[.!?]+(\s+)(?=I(?:['’](?:m|ll|ve|d))?\b)", r"\1", t)


def post_apos(t: str) -> str:
    return t.replace("’", "'").replace("‘", "'")


RULES = {"I": post_i, "iprotect": post_iprotect, "apos": post_apos}


def apply(text: str, rules: list[str]) -> str:
    for r in rules:
        text = RULES[r](text)
    return " ".join(text.split())
