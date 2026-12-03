# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at https://mozilla.org/MPL/2.0/.
"""Small DOCX reader for the transcripts of the Errington JJE1 field recordings.

It uses only the standard library (zipfile and ElementTree) and reads word/document.xml directly. That gives
the cleaning step the run-level details it needs: which text is highlighted and where footnotes are
referenced. The same file always gives the same result.

This module is imported by clean_transcripts.py; it is not run on its own.

read_docx(path_or_file) returns a list of paragraphs. Each paragraph is a list of (kind, value) segments:
  ("t", text)    ordinary run text (w:t). A tab or line break becomes one space, a non-breaking hyphen "-".
  ("hl", text)   text of a highlighted run (the run carries w:highlight).
  ("fn", id)     a footnote reference. The footnote body lives in word/footnotes.xml, which is never opened,
                 so footnote text is never read as speech.
Only paragraphs directly under the document body are returned, and text inside text boxes is skipped.

Reads:   one .docx, given as a path or a file-like object.
Writes:  nothing.
"""
import zipfile, xml.etree.ElementTree as ET

# The WordprocessingML namespace, in the form ElementTree puts in front of every tag name.
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _runs(p):
    """Return every run (w:r) found anywhere under paragraph `p`.

    read_docx does not use this helper; it filters text-box runs itself.
    """
    out = []
    # This loop visits every element and collects nothing, so it has no effect on the result.
    for el in p.iter():
        if el.tag == W + "txbxContent":
            continue
    for r in p.findall(".//" + W + "r"):
        out.append(r)
    return out


def read_docx(path_or_file):
    """Read one DOCX and return its body paragraphs as lists of (kind, value) segments (see the header)."""
    z = zipfile.ZipFile(path_or_file)
    root = ET.fromstring(z.read("word/document.xml"))
    body = root.find(W + "body")
    paras = []

    # Only paragraphs that are direct children of the body. Tables and other containers are not entered.
    for p in body:
        if p.tag != W + "p":
            continue

        # Note which runs sit inside a text box, so they can be left out below.
        txbx_runs = set()
        for tb in p.iter(W + "txbxContent"):
            for r in tb.iter(W + "r"):
                txbx_runs.add(id(r))

        segs = []
        for r in p.iter(W + "r"):
            if id(r) in txbx_runs:
                continue

            # A run is highlighted when its properties (w:rPr) contain w:highlight.
            rpr = r.find(W + "rPr")
            hl = rpr is not None and rpr.find(W + "highlight") is not None

            # Turn the children of the run into segments. Any other kind of child is ignored.
            for ch in r:
                if ch.tag == W + "t":
                    segs.append(("hl" if hl else "t", ch.text or ""))
                elif ch.tag in (W + "tab", W + "br", W + "cr"):
                    segs.append(("t", " "))
                elif ch.tag == W + "footnoteReference":
                    segs.append(("fn", ch.get(W + "id")))
                elif ch.tag == W + "noBreakHyphen":
                    segs.append(("t", "-"))
        paras.append(segs)
    return paras


def plain(segs, keep_hl=True):
    """Join the text of one paragraph's segments into a string.

    Footnote references are left out. Highlighted text is included unless keep_hl is False.
    """
    return "".join(t for k, t in segs if k == "t" or (k == "hl" and keep_hl))
