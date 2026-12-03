#!/usr/bin/env python
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Clean the Errington DOCX transcripts and turn them into word tokens, per document and per recording.

This is the first step of the transcript-repair pipeline (run_alignment.sh calls it first). The transcripts
of these field recordings are Word files that follow transcribers' conventions: speaker labels, notes in
parentheses and brackets, symbols for latching, truncation and unintelligible speech. The rules below remove
what is not speech, keep what is, and mark the places the transcript itself gives as unintelligible or left
out. The same input always gives the same output.

Reads:
  --zip           a zip with the .docx transcripts. They are taken in file-name order, and that order gives
                  each document its number (DOCX 1, 2, ...).
  --audio-names   a text file with one recording catalogue id per line (they look like JJE1-END01-A). The
                  position of a line is the recording number (1, 2, ...).
  The recording-to-document table in main() is written for this corpus. The .docx names have to follow its
  tape/side naming, and the zip and the names file have to contain the documents and ids the table lists.

Writes, under --out:
  docNN.tokens.json       the tokens of document NN
  recNN.transcript.json   the tokens of recording NN, joined from the document(s) mapped to it. The later
                          steps pair this file with the audio file recNN.wav.
  cleaning_stats.json     how often each rule fired, and the recording-to-document mapping

Token fields:
  w   the word as it will appear in a label: punctuation attached, organisers' text normalisation not yet
      applied (make_clips.py applies it when it builds a clip label)
  a   its alignment pieces: the a-z/apostrophe strings that MMS_FA, torchaudio's forced-alignment model, can
      spell
  t   speaker-turn index
  p   paragraph index
  f   flags: "digit", "acronym", "proper"
A token {"unk": 1, "t": ..., "p": ...} stands for a stretch the transcript marks as unintelligible or left
out. Tokens in recNN.transcript.json also carry "doc", the number of the document they came from.

Run:
  python3 clean_transcripts.py --zip TRANSCRIPTS.zip --audio-names AUDIO_NAMES.txt --out text
  It needs the `wordfreq` package, which the English-note test uses.

The rules were designed from aggregate statistics of the markers in the documents. The script prints rule
counts and document/recording numbers only; it never prints transcript text.
"""
import argparse, collections, io, json, os, re, sys, zipfile

# The helper modules live next to this file.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from errington_docx import read_docx, plain
from common import align_form, official_normalize
from wordfreq import zipf_frequency

# A speaker label: one capital letter, optionally followed by one more letter, or three capitals, or "?".
LAB = r"(?:[A-Z][A-Za-z]?|[A-Z]{3}|\?)"

# A label at the start of a paragraph, followed by ":" or ";". It may sit behind "(" or "[" and be followed
# by "|". A single lower-case letter is accepted as a label here too.
LABEL_START = re.compile(r"^\s*[\(\[]?\s*(?:" + LAB + r"|[a-z])\s*[:;]\s*\|?\s*")

# A label followed by ":" in the middle of a paragraph. It starts a new turn within the paragraph.
LABEL_MID = re.compile(r"(?:(?<=^)|(?<=[\s(\[|/\"]))" + LAB + r"\s*:(?=[\s\"'/|(]|$)")

# The innermost "( ... )" and "[ ... ]" groups.
PAREN = re.compile(r"\(([^()]*)\)")
BRACK = re.compile(r"\[[^\[\]]*\]")

# Markers that the cleaning writes into the text: UNK for a stretch the transcript marks as unintelligible,
# TURN for a change of speaker. main() turns them into "unk" tokens and turn indices.
UNK = " ⟦UNK⟧ "
TURN = " ⟦T⟧ "

# English words that point to a transcriber's note rather than speech: typical note words and common function
# words. Used by english_like().
EN_NOTE = {"laugh", "laughs", "laughing", "laughter", "unclear", "inaudible", "cough", "coughs", "noise",
           "tape", "end", "side", "break", "pause", "long", "silence", "unintelligible", "overlap",
           "overlapping", "both", "all", "together", "whisper", "whispers", "sings", "singing", "crying",
           "sneeze", "music", "someone", "speaking", "talking", "speaker", "voice", "voices", "background",
           "the", "of", "and", "to", "in", "is", "it", "with", "for", "on", "at", "that", "this", "not",
           "he", "she", "they", "was", "are", "be", "a", "an", "or", "as", "by", "from", "means", "meaning",
           "lit", "sic"}


def english_like(tokens):
    """True when at least half of `tokens` look English.

    A token looks English if it is in EN_NOTE, or if wordfreq rates it as a common English word (Zipf
    frequency of 4.0 or more) that is rarer in Indonesian by more than one Zipf point.
    """
    if not tokens:
        return False
    n = 0
    for t in tokens:
        tl = t.lower()
        en, idf = zipf_frequency(tl, "en"), zipf_frequency(tl, "id")
        n += (tl in EN_NOTE) or (en >= 4.0 and en > idf + 1)
    return n / len(tokens) >= 0.5


def clean_paragraph(x, C, main_vocab):
    """Clean the text of one paragraph; its leading speaker label has already been removed.

    Returns the text with a ⟦T⟧ marker where a new speaker turn starts and a ⟦UNK⟧ marker where the transcript
    marks speech as unintelligible. Each rule that fires is counted in `C` under its own category name.
    `main_vocab` is accepted but not used.
    """
    # 1. Parentheses, innermost first, in up to four rounds so that nested ones are handled too. The content
    #    decides what happens; the first case that fits applies:
    #      starts with a speaker label    another speaker cutting in: it becomes a turn of its own
    #      question marks only            unintelligible: UNK
    #      contains a digit               a counter or numeric note: removed
    #      at least half English words    a transcriber's note: removed
    #      contains an underscore         speech with a gap: UNK
    #      anything else                  speech: the parentheses go, the words stay (any "?" is dropped)
    for _ in range(4):
        def rep(m):
            inner = m.group(1)
            letters = re.findall(r"[A-Za-zəƏ']+", inner)
            if re.match(r"^\s*" + LAB + r"\s*:", inner):
                C["paren_interjection_other_speaker"] += 1
                return TURN + re.sub(r"^\s*" + LAB + r"\s*:\s*", " ", inner) + TURN
            if re.fullmatch(r"\s*\?+\s*", inner):
                C["paren_unintelligible_(?)"] += 1
                return UNK
            if re.search(r"\d", inner):
                C["paren_counter_or_numeric_note_removed"] += 1
                return " "
            if english_like(letters):
                C["paren_english_note_removed"] += 1
                return " "
            if "_" in inner:
                C["paren_with_gap_unk"] += 1
                return UNK
            if "?" in inner:
                C["paren_uncertain_speech_kept"] += 1
            else:
                C["paren_speech_unwrapped"] += 1
            return " " + inner.replace("?", " ") + " "

        y = PAREN.sub(rep, x)
        if y == x:
            break
        x = y

    # Any parenthesis still present after that is removed.
    n_open = x.count("(") + x.count(")")
    if n_open:
        C["stray_paren_removed"] += n_open
        x = x.replace("(", " ").replace(")", " ")

    # 2. Square brackets: a bracketed note is removed whole, then any bracket left on its own.
    nb = len(BRACK.findall(x))
    if nb:
        C["bracket_note_removed"] += nb
        x = BRACK.sub(" ", x)
    if "[" in x or "]" in x:
        C["stray_bracket_removed"] += x.count("[") + x.count("]")
        x = x.replace("[", " ").replace("]", " ")

    # 3. A speaker label in mid-paragraph becomes a turn marker.
    nm = len(LABEL_MID.findall(x))
    if nm:
        C["speaker_label_mid_paragraph"] += nm
        x = LABEL_MID.sub(TURN, x)

    # 4. Transcription symbols. Bars, latch marks (=) and a few other symbols become spaces.
    for sym, cat in (("|", "bar_mark_removed"), ("=", "latch_mark_removed"),
                     ("*", "misc_symbol_removed"), ("¯", "misc_symbol_removed"),
                     ("+", "misc_symbol_removed"), ("®", "misc_symbol_removed")):
        k = x.count(sym)
        if k:
            C[cat] += k
            x = x.replace(sym, " ")

    # Every slash becomes a space. Only slashes at the start of a token are counted.
    k = len(re.findall(r"(?:(?<=\s)|^)/", x))
    if k:
        C["slash_mark_removed"] += k
    x = x.replace("/", " ")

    # "~" with a number after it is a numeric note and is removed with the number. Any other "~" is removed.
    k = len(re.findall(r"~\d+[,.]?", x))
    if k:
        C["tilde_numeric_note_removed"] += k
        x = re.sub(r"~\d+[,.]?", " ", x)
    if "~" in x:
        C["misc_symbol_removed"] += x.count("~")
        x = x.replace("~", " ")

    # A "#" standing alone becomes UNK; any other "#" is removed. "&" becomes UNK.
    k = len(re.findall(r"(?<!\S)#(?!\S)", x))
    if k:
        C["hash_unintelligible_unk"] += k
        x = re.sub(r"(?<!\S)#(?!\S)", UNK, x)
    if "#" in x:
        C["misc_symbol_removed"] += x.count("#")
        x = x.replace("#", " ")
    if "&" in x:
        C["ampersand_unk"] += x.count("&")
        x = x.replace("&", UNK)

    # Double quotes are removed. Curly apostrophes become straight ones.
    k = sum(x.count(q) for q in ('"', "“", "”"))
    if k:
        C["quote_mark_removed"] += k
        for q in ('"', "“", "”"):
            x = x.replace(q, " ")
    x = x.replace("’", "'").replace("‘", "'")

    # 5. Underscores mark a gap. A token that contains one becomes UNK, whether it is a bare gap or a partly
    #    heard word; the two cases are counted separately.
    def urep(m):
        tok = m.group(0)
        if re.search(r"[A-Za-zəƏ]", tok):
            C["underscore_partial_word_unk"] += 1
        else:
            C["underscore_gap_unk"] += 1
        return UNK

    x = re.sub(r"\S*_+\S*", urep, x)

    # 6. Dashes. Dashes standing alone are removed. A hyphen left at the end or the start of a word (a
    #    truncation) is stripped. Hyphens inside a word stay. Any em or en dash still present becomes a space.
    k = len(re.findall(r"(?<!\S)[-—–]+(?!\S)", x))
    if k:
        C["standalone_dash_removed"] += k
        x = re.sub(r"(?<!\S)[-—–]+(?!\S)", " ", x)
    k = len(re.findall(r"(?<=[A-Za-zəƏ])-+(?=[\s.,?!]|$)", x)) + len(
        re.findall(r"(?:(?<=\s)|^)-+(?=[A-Za-zəƏ])", x))
    if k:
        C["truncation_hyphen_stripped"] += k
        x = re.sub(r"(?<=[A-Za-zəƏ])-+(?=[\s.,?!]|$)", "", x)
        x = re.sub(r"(?:(?<=\s)|^)-+(?=[A-Za-zəƏ])", "", x)
    x = x.replace("—", " ").replace("–", " ")

    # 7. Spelling conventions. Schwa is written as plain e (E for the capital). A capital A inside a word is
    #    lower-cased; words written entirely in capitals are left as they are.
    k = x.count("ə") + x.count("Ə")
    if k:
        C["schwa_to_e"] += k
        x = x.replace("ə", "e").replace("Ə", "E")

    def inner_a(m):
        tok = m.group(0)
        if tok.isupper():
            return tok
        new = tok[0] + re.sub(r"A", "a", tok[1:]) if len(tok) > 1 else tok
        if new != tok:
            C["inner_capital_A_to_a"] += sum(1 for a, b in zip(tok, new) if a != b)
        return new

    x = re.sub(r"[A-Za-z']+", inner_a, x)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--audio-names", required=True,
                    help="text file: one recording catalog id per line in index order (private)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # The documents, in file-name order. That order numbers them from 1.
    z = zipfile.ZipFile(a.zip)
    infos = sorted([i for i in z.infolist() if i.filename.endswith(".docx")], key=lambda x: x.filename)
    C = collections.Counter()
    docs = []

    # Pass 0: read the body paragraphs of every document. Everything before the first paragraph that opens
    # with a speaker label is treated as a header and left out (a document with no such paragraph contributes
    # no text). Footnote references and highlighted runs are counted; highlighted text stays in as ordinary text.
    for di, info in enumerate(infos, 1):
        paras = read_docx(io.BytesIO(z.read(info)))
        texts = [plain(s) for s in paras]
        first = next((i for i, x in enumerate(texts) if LABEL_START.match(x)), None)
        C["header_paragraphs_excluded"] += first if first is not None else len(texts)
        C["footnote_refs_ignored(glosses/notes live in footnotes.xml)"] += sum(
            1 for s in paras for k, _ in s if k == "fn")
        C["highlighted_runs_kept_as_text"] += sum(1 for s in paras for k, t in s if k == "hl" and t.strip())
        docs.append((di, info.filename.split("/")[-1], texts[first:] if first is not None else []))

    # Vocabulary of the main text: lower-case tokens outside parentheses and brackets. It is handed to
    # clean_paragraph, which does not use it.
    main_vocab = collections.Counter()
    for di, name, body in docs:
        for x in body:
            y = LABEL_START.sub(" ", x, count=1)
            y = re.sub(r"\([^()]*\)|\[[^\]]*\]", " ", y)
            main_vocab.update(t for t in re.findall(r"[a-zə']+", y))

    # Pass 1: clean every paragraph and number the speaker turns. A paragraph that opens with a label starts
    # a new turn; a paragraph without one continues the current turn.
    cleaned = []
    for di, name, body in docs:
        turns = []   # list of (turn_id, para_id, text)
        tid = -1
        for pi, x in enumerate(body):
            if not x.strip():
                continue
            m = LABEL_START.match(x)
            if m:
                C["speaker_label_paragraph_start"] += 1
                tid += 1
                x = x[m.end():]
            else:
                C["paragraph_without_label(continuation)"] += 1
                if tid < 0:
                    tid = 0
            y = clean_paragraph(x, C, main_vocab)

            # Each turn marker created inside the paragraph starts a further turn.
            parts = y.split(TURN.strip())
            for k, part in enumerate(parts):
                if k > 0:
                    tid += 1
                turns.append((tid, pi, part))
        cleaned.append((di, name, turns))

    # Casing evidence, counted over all documents after the cleaning above. For each word: how often it is
    # written in lower case, and how often in Title Case at a sentence start and in mid-sentence. A token is
    # at a sentence start when it opens a turn or follows a token that ends in . ? ! or :
    # The decisions further down use the lower-case and the mid-sentence counts.
    lower_ct, title_mid, title_init = collections.Counter(), collections.Counter(), collections.Counter()

    def is_title(core):
        return bool(core) and core[0].isupper() and (
            len(core) == 1 or core[1:].replace("-", "").replace("'", "").islower())

    for di, name, turns in cleaned:
        prev_tid, prev_end = None, True
        for tid, pi, text in turns:
            for tok in text.split():
                if tok == UNK.strip():
                    continue
                initial = (tid != prev_tid) or prev_end
                prev_tid = tid
                core = re.sub(r"[^A-Za-z'-]", "", tok)
                prev_end = bool(re.search(r"[.?!:]$", tok))
                if not core:
                    continue
                if core.islower():
                    lower_ct[core] += 1
                elif is_title(core):
                    (title_init if initial else title_mid)[core.lower()] += 1

    # Build the tokens of every document and write docNN.tokens.json.
    out_docs = {}
    for di, name, turns in cleaned:
        toks = []
        prev_tid, prev_end = None, True
        for tid, pi, text in turns:
            for raw in text.split():
                # An unintelligible stretch becomes a token of its own.
                if raw == UNK.strip():
                    toks.append({"unk": 1, "t": tid, "p": pi})
                    C["tokens_unk"] += 1
                    continue
                initial = (tid != prev_tid) or prev_end
                prev_tid = tid
                prev_end = bool(re.search(r"[.?!:]$", raw))
                core = re.sub(r"[^A-Za-z'-]", "", raw)
                flags = []
                w = raw

                # A token with a digit is kept and flagged.
                if re.search(r"\d", raw):
                    flags.append("digit")
                    C["tokens_with_digit_kept_flagged"] += 1

                # Casing. A word in ALL CAPITALS (two characters or more) is lower-cased if its lower-case
                # form occurs at least three times; otherwise it is kept and flagged as an acronym. A word
                # that starts with a capital has that capital lower-cased if the counts say it is a common
                # word; otherwise it is kept and flagged as a proper noun.
                if core and len(core) >= 2 and core.replace("-", "").replace("'", "").isupper():
                    if lower_ct[core.lower()] >= 3:
                        w = raw.lower()
                        C["allcaps_common_word_lowercased"] += 1
                    else:
                        flags.append("acronym")
                        C["allcaps_kept_as_acronym"] += 1
                elif core and core[0].isupper():
                    lc, tm = lower_ct[core.lower()], title_mid[core.lower()]
                    if initial:
                        # At a sentence start: seen in lower case at least as often as in Title Case in
                        # mid-sentence. A word seen in neither way also counts as common.
                        common_word = lc >= tm
                    else:
                        # In mid-sentence: seen in lower case at least three times, and at least twice as
                        # often as in mid-sentence Title Case.
                        common_word = lc >= 3 and lc >= 2 * tm
                    if common_word:
                        w = re.sub(r"[A-Z]", lambda m: m.group(0).lower(), raw, count=1)
                        C["titlecase_common_word_lowercased" + ("_initial" if initial else "_mid")] += 1
                    else:
                        flags.append("proper")
                        C["titlecase_kept_as_proper_noun" + ("_initial" if initial else "_mid")] += 1

                # A token with no alignable letters and no digit is punctuation only. It is dropped as a
                # token. When the token before it is a word, its characters are attached to that word, so
                # that sentence punctuation is kept.
                al = align_form(w)
                if not al and not re.search(r"\d", raw):
                    C["punctuation_only_token_dropped"] += 1
                    if toks and "unk" not in toks[-1]:
                        toks[-1]["w"] += raw.strip()
                    continue
                toks.append({"w": w, "a": al, "t": tid, "p": pi, "f": flags})
                C["tokens_word"] += 1
        out_docs[di] = {"docx_index": di, "tokens": toks}
        with open(os.path.join(a.out, f"doc{di:02d}.tokens.json"), "w", encoding="utf-8") as fh:
            json.dump(out_docs[di], fh, ensure_ascii=False)

    # Per-recording transcripts. Recordings are numbered by their position in --audio-names.
    names = [l.strip() for l in open(a.audio_names) if l.strip()]
    rec_index = {n: i + 1 for i, n in enumerate(names)}

    # Index the documents by what their file names say: tape number, side (A, B or none) and the rest of the
    # name in lower case.
    doc_key = {}
    for di, name, _ in cleaned:
        m = re.match(r"END(?:ANG|NG)(\d{1,2})([AB])?\.(.*)$", name, re.I)
        doc_key[(int(m.group(1)), (m.group(2) or "").upper(), m.group(3).lower())] = di

    def D(t, s, v="t#p.docx"):
        return doc_key[(t, s, v)]

    # Recording -> document(s), following the mapping worked out in our earlier forced-alignment pass over
    # these recordings. Most recordings take the document of the same tape and side. For tapes 1 and 3 the
    # sides are crossed, END04-A takes the side-B document of tape 4, END15-A takes both documents of tape
    # 15, and tape 16 uses the files ending in "tap.docx". The side-A document of tape 4 is not placed here;
    # apply_mapping_fix.py does that afterwards.
    FINAL = {"JJE1-END01-A": [D(1, "B")], "JJE1-END01-B": [D(1, "A")],
             "JJE1-END02-A": [D(2, "A")], "JJE1-END02-B": [D(2, "B")],
             "JJE1-END03-A": [D(3, "B")], "JJE1-END03-B": [D(3, "A")],
             "JJE1-END04-A": [D(4, "B")],
             "JJE1-END05-A": [D(5, "A")], "JJE1-END05-B": [D(5, "B")],
             "JJE1-END06-A": [D(6, "A")], "JJE1-END06-B": [D(6, "B")],
             "JJE1-END07-A": [D(7, "A")], "JJE1-END07-B": [D(7, "B")],
             "JJE1-END08-A": [D(8, "A")], "JJE1-END08-B": [D(8, "B")],
             "JJE1-END09-A": [D(9, "A")], "JJE1-END09-B": [D(9, "B")],
             "JJE1-END10-A": [D(10, "")],
             "JJE1-END11-A": [D(11, "A")], "JJE1-END11-B": [D(11, "B")],
             "JJE1-END12-A": [D(12, "A")], "JJE1-END12-B": [D(12, "B")],
             "JJE1-END13-B": [D(13, "")],
             "JJE1-END15-A": [D(15, "A"), D(15, "B")],
             "JJE1-END16-A": [D(16, "A", "tap.docx")], "JJE1-END16-B": [D(16, "B", "tap.docx")]}
    unused = sorted(set(out_docs) - {d for v in FINAL.values() for d in v})

    # Join the documents of each recording into one token list. Turn indices are shifted so that they keep
    # rising from one document to the next, and each token notes the document it came from.
    rec_map = {}
    for rec, dl in FINAL.items():
        ri = rec_index[rec]
        toks = []
        tid_off = 0
        for d in dl:
            for t in out_docs[d]["tokens"]:
                t2 = dict(t)
                t2["t"] = t["t"] + tid_off
                t2["doc"] = d
                toks.append(t2)
            tid_off = (toks[-1]["t"] + 1) if toks else 0
        rec_map[ri] = dl
        with open(os.path.join(a.out, f"rec{ri:02d}.transcript.json"), "w", encoding="utf-8") as fh:
            json.dump({"rec_index": ri, "docx_indices": dl, "tokens": toks}, fh, ensure_ascii=False)

    # Summary, written to cleaning_stats.json and printed: the rule counts, the mapping, the documents not
    # mapped to any recording, and the recordings without a transcript.
    stats = {"categories": dict(sorted(C.items())), "recording_to_docx_indices": rec_map,
             "docx_not_mapped_to_audio": unused,
             "untranscribed_recording_indices": sorted(set(range(1, len(names) + 1)) - set(rec_map))}
    json.dump(stats, open(os.path.join(a.out, "cleaning_stats.json"), "w"), indent=1)
    for k, v in sorted(C.items()):
        print(f"{k:60s} {v}")
    print("recordings with transcript:", len(rec_map),
          " untranscribed recording indices:", stats["untranscribed_recording_indices"],
          " unmapped docx indices:", unused)


if __name__ == "__main__":
    main()
