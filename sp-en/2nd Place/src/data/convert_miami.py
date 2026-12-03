#!/usr/bin/env python3
"""Convert Bangor Miami CHAT transcripts into dev-style training segments.

    python scripts/convert_miami.py --chat-dir data/raw/mdc/bangor_miami/miami/chat \
        --out data/processed/miami_segments.csv [--max-seg 25 --max-gap 1.5]

Per conversation: parse main tiers (*SPK) with their time bullets, clean CHAT codes into plain verbatim text
in the dev convention (repetitions kept, fillers as plain words, `okay`, `going to`, accents kept), then merge
consecutive utterances (any speaker, time order) into segments of <= --max-seg seconds with gaps <= --max-gap.
Utterances with unintelligible material (xxx/yyy/www) or without bullets break the segment and are dropped.

Output CSV: seg_id, convo_id, start_s, end_s, n_utts, speakers, text. Console: aggregate counts only.
Licence: Bangor Miami is GPL-3.0-or-later (MDC); derived segments inherit it.
"""

from __future__ import annotations

import argparse
import csv
import re
import unicodedata
from pathlib import Path

BULLET = re.compile(r"\x15(\d+)_(\d+)\x15")
DROP_UTT = re.compile(r"\b(xxx|yyy|www)\b")
REPL = [  # (pattern, replacement), applied in order to the utterance text
    (re.compile(r"\[:\s[^\]]*\]"), ""),            # [: target] -> keep the original (verbatim) word
    (re.compile(r"\[[=+*%]!?\s[^\]]*\]"), ""),    # [= expl] [=! para] [+ post] [* err] [% com]
    (re.compile(r"\[-\s\w+\]"), ""),               # [- spa] language precode
    (re.compile(r"\[/{1,3}\]|\[\?\]|\[\"\]|\[<\]|\[>\]|\[!+\]|\[\^[^\]]*\]"), ""),  # retracing, uncertainty etc.
    (re.compile(r"&=\S+"), ""),                    # &=laughs events
    (re.compile(r"&[-~+]?(\S+)"), r"&\1"),         # normalise fragment/filler markers to &word
    (re.compile(r"\+[\"<,+^/.?!]*[.?!]?"), " "),   # +< +" +/. +//. +... +, ++ etc.
    (re.compile(r"\(\.+\)"), " "),                 # pauses
    (re.compile(r"@s:[\w&+]+"), ""),               # language markers
    (re.compile(r"@\w+"), ""),                     # other special forms (@l @c @n ...)
    (re.compile(r"(?<!\S)0\S+"), ""),              # omitted words
    (re.compile(r"[<>]"), ""),
    (re.compile(r"\((\w+)\)"), r"\1"),             # (be)cause -> because
    (re.compile(r"(?<=\w)[_+](?=\w)"), " "),       # compounds
    (re.compile(r"[‹›“”„()\[\]*/:]"), ""),
]
FILLER_FRAG = {"uh", "um", "eh", "ah", "em", "er", "mm", "hm", "mhm", "mmhm"}
MAP = {"gonna": "going to", "wanna": "want to", "gotta": "got to", "ok": "okay", "o k": "okay", "ah": "uh",
       "mmhm": "mm", "mhm": "mm", "hmm": "mm", "okey": "okay"}


def clean(text: str) -> str | None:
    t = unicodedata.normalize("NFC", text)
    t = BULLET.sub(" ", t)
    if DROP_UTT.search(t):
        return None
    for rx, rep in REPL:
        t = rx.sub(rep, t)
    toks = []
    for w in t.split():
        if w.startswith("&"):  # filler kept as a word, other fragments dropped
            core = w[1:].strip(".,?!").lower()
            if core in FILLER_FRAG:
                toks.append(MAP.get(core, core))
            continue
        toks.append(w)
    t = " ".join(toks)
    t = re.sub(r"\bo k\b", "okay", t, flags=re.I)
    t = " ".join(MAP.get(w.lower(), w) if w.lower() in MAP else w for w in t.split())
    t = re.sub(r"\s+([.?!,])", r"\1", t)          # attach terminators
    t = re.sub(r"([.?!]){2,}", r"\1", t).strip()
    t = re.sub(r"^[.?!, ]+", "", t)
    if not re.search(r"\w", t):
        return None
    if t[-1] not in ".?!":
        t += "."
    return t[0].upper() + t[1:]


def parse(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    utts, cur = [], None
    for ln in lines:
        if ln.startswith("*"):
            if cur:
                utts.append(cur)
            spk, _, body = ln[1:].partition(":")
            cur = {"spk": spk, "raw": body.strip()}
        elif ln.startswith("\t") and cur is not None:
            cur["raw"] += " " + ln.strip()
        elif ln[:1] in "%@":
            if cur:
                utts.append(cur)
            cur = None
    if cur:
        utts.append(cur)
    out = []
    for u in utts:
        m = BULLET.search(u["raw"])
        if not m:
            out.append({"spk": u["spk"], "start": None, "end": None, "text": None})
            continue
        s, e = int(m.group(1)) / 1000, int(m.group(2)) / 1000
        out.append({"spk": u["spk"], "start": s, "end": e, "text": clean(u["raw"]) if e > s else None})
    return out


def segments(utts: list[dict], max_seg: float, max_gap: float) -> list[dict]:
    segs, cur = [], None
    for u in sorted((u for u in utts), key=lambda u: (u["start"] if u["start"] is not None else -1)):
        if u["text"] is None or u["start"] is None:
            if cur:
                segs.append(cur)
            cur = None
            continue
        if cur and (u["start"] - cur["end"] <= max_gap) and (max(u["end"], cur["end"]) - cur["start"] <= max_seg):
            cur["end"] = max(cur["end"], u["end"])
            cur["texts"].append(u["text"])
            cur["spk"].add(u["spk"])
        else:
            if cur:
                segs.append(cur)
            cur = {"start": u["start"], "end": u["end"], "texts": [u["text"]], "spk": {u["spk"]}}
    if cur:
        segs.append(cur)
    return segs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--chat-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-seg", type=float, default=25.0)
    ap.add_argument("--max-gap", type=float, default=1.5)
    ap.add_argument("--min-seg", type=float, default=1.0)
    ap.add_argument("--id-tag", default="", help="prefix for segment indices (keeps ids unique across variants)")
    a = ap.parse_args(argv)
    rows, n_utt, n_drop, hours = [], 0, 0, 0.0
    for p in sorted(Path(a.chat_dir).glob("*.cha")):
        utts = parse(p)
        n_utt += len(utts)
        n_drop += sum(1 for u in utts if u["text"] is None)
        for i, s in enumerate(segments(utts, a.max_seg, a.max_gap)):
            d = s["end"] - s["start"]
            if d < a.min_seg:
                continue
            hours += d / 3600
            rows.append({"seg_id": f"{p.stem}_{a.id_tag}{i:04d}", "convo_id": p.stem, "start_s": round(s["start"], 3),
                         "end_s": round(s["end"], 3), "n_utts": len(s["texts"]), "speakers": len(s["spk"]),
                         "text": " ".join(s["texts"])})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    durs = sorted(r["end_s"] - r["start_s"] for r in rows)
    print(f"utterances {n_utt}, dropped {n_drop}; segments {len(rows)}, {hours:.1f} h, "
          f"dur p50 {durs[len(durs) // 2]:.1f}s p95 {durs[int(len(durs) * .95)]:.1f}s; "
          f"multi-speaker {sum(1 for r in rows if r['speakers'] > 1)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
