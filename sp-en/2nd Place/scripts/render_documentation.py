"""Render the numbered winner questionnaire, matching-font figures and page previews.

Install requirements/documentation-lock.txt, then run this script from any directory.
All fonts are supplied under assets/fonts; no system fonts or hosted resources are used.
"""
from __future__ import annotations

import html
import json
import re
import textwrap
import xml.etree.ElementTree as ET
from pathlib import Path
from fontTools.ttLib import TTFont as OpenTypeFont
from fontTools.pens.svgPathPen import SVGPathPen

from pygments import lex
from pygments.lexers import PythonLexer
from pygments.token import Comment, Keyword, String as StringToken, Name
from reportlab.graphics import renderSVG
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, Flowable, Frame, Image, KeepTogether, ListFlowable,
    ListItem, PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
W = A4[0] - 100
BLUE = colors.HexColor("#173f5b")
ACCENT = colors.HexColor("#137f82")
INK = colors.HexColor("#283c4b")
MUTED = colors.HexColor("#637682")
PALE = colors.HexColor("#f0f5f7")
RULE = colors.HexColor("#dce5ea")
ZERO = colors.HexColor("#94a5b0")
LIGHT_ACCENT = colors.HexColor("#9cc7c5")
CODE_QA = []


def register_fonts():
    for alias, filename in [
        ("Sans", "DejaVuSans.ttf"), ("SansBold", "DejaVuSans-Bold.ttf"),
        ("Mono", "DejaVuSansMono.ttf"),
    ]:
        pdfmetrics.registerFont(TTFont(alias, str(ROOT / "assets/fonts" / filename)))
    pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="SansBold",
                                 italic="Sans", boldItalic="SansBold")


def inline(value):
    value = html.escape(value)
    value = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)",
                   r'<link href="\2" color="#137f82">\1</link>', value)
    value = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", value)
    value = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", value)
    tick = re.escape(chr(96))
    value = re.sub(tick + r"([^" + tick + r"]+)" + tick, r"\1", value)
    return value


def styles():
    body = ParagraphStyle("Body", fontName="Sans", fontSize=10.1, leading=14.6,
                          textColor=INK, spaceAfter=6)
    return {
        "body": body,
        "h2": ParagraphStyle("Question", parent=body, fontName="SansBold", fontSize=14,
                            leading=19, textColor=BLUE, spaceBefore=10,
                            spaceAfter=9, keepWithNext=True),
        "h3": ParagraphStyle("Subhead", parent=body, fontName="SansBold", fontSize=10.5,
                            leading=15, textColor=BLUE, spaceBefore=10,
                            spaceAfter=5, keepWithNext=True),
        "caption": ParagraphStyle("Caption", parent=body, fontSize=8, leading=11,
                                 textColor=MUTED, spaceAfter=7, keepWithNext=False),
        "codecaption": ParagraphStyle("CodeCaption", parent=body, fontSize=7.8, leading=11,
                                     textColor=MUTED, spaceAfter=6, keepWithNext=True),
        "small": ParagraphStyle("Small", parent=body, fontSize=8.5, leading=12,
                               textColor=MUTED, spaceAfter=6),
        "table": ParagraphStyle("Cell", parent=body, fontSize=8.2, leading=11.8, spaceAfter=0),
    }


def bullets(values, st, compact=False):
    style = st["body"] if not compact else ParagraphStyle(
        "GlanceBullet", parent=st["body"], fontSize=9.5, leading=14, spaceAfter=5)
    return ListFlowable(
        [ListItem(Paragraph(inline(v), style)) for v in values],
        bulletType="bullet", start="circle", leftIndent=13, bulletFontName="Sans",
        bulletFontSize=8.5, bulletOffsetY=-1.5, spaceAfter=5,
    )


def panel(values, st):
    title = Paragraph("At a glance", st["h3"])
    box = Table([[title], [bullets(values, st, compact=True)]], colWidths=[W],
                cornerRadii=[7, 7, 7, 7])
    box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), PALE),
        ("LEFTPADDING", (0, 0), (-1, -1), 14),
        ("RIGHTPADDING", (0, 0), (-1, -1), 14),
        ("TOPPADDING", (0, 0), (-1, 0), 8),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 10),
    ]))
    return KeepTogether([box, Spacer(1, 5)])


class StatTiles(Flowable):
    def __init__(self):
        Flowable.__init__(self)
        self.width, self.height = W, 66

    def draw(self):
        c = self.canv
        width = (W - 21) / 4
        tiles = [("0.1016", "Private WER"), ("0.1021", "Public WER"),
                 ("7-model", "ensemble"), ("1,712 s", "592 clips · A100")]
        for i, (value, label) in enumerate(tiles):
            x = i * (width + 7)
            c.setFillColor(PALE)
            c.roundRect(x, 4, width, 58, 6, stroke=0, fill=1)
            c.setFillColor(ACCENT if i == 0 else BLUE)
            c.setFont("SansBold", 16)
            c.drawString(x + 11, 34, value)
            c.setFont("Sans", 8.3)
            c.setFillColor(MUTED)
            c.drawString(x + 11, 17, label)


class CodeBlock(Flowable):
    """Highlighted code with common excerpt indentation removed for display."""
    def __init__(self, code):
        Flowable.__init__(self)
        code = textwrap.dedent(code)
        self.code = code
        self.lines = code.split("\n")
        longest = max(pdfmetrics.stringWidth(line, "Mono", 1) for line in self.lines)
        self.size = 7.1
        assert longest*self.size <= W-4, "code line exceeds the fixed display width"
        self.leading = self.size * 1.55
        self.width = W
        self.height = len(self.lines) * self.leading + 24
        self.tokens = list(lex(code, PythonLexer(stripnl=False, ensurenl=False)))
        assert "".join(v for _, v in self.tokens) == code
        CODE_QA.append({"lines": len(self.lines), "font_size": self.size,
                        "max_line_width": longest * self.size,
                        "available_width": W-4, "wrapped": False, "common_indent_removed": True})

    def draw(self):
        c = self.canv
        c.setFillColor(colors.HexColor("#f2f4f6"))
        c.roundRect(-8, 0, self.width+16, self.height, 7, stroke=0, fill=1)
        c.setFont("Mono", self.size)
        x, y = 2, self.height - 13 - self.size
        for token, value in self.tokens:
            color = MUTED if token in Comment else (
                ACCENT if token in StringToken or token in Keyword or token in Name.Builtin else INK)
            c.setFillColor(color)
            parts = value.split("\n")
            for i, part in enumerate(parts):
                if i:
                    x, y = 2, y - self.leading
                if part:
                    c.drawString(x, y, part)
                    x += pdfmetrics.stringWidth(part, "Mono", self.size)


def table(rows, st):
    header = [re.sub(r"\*\*", "", c) for c in rows[0]]
    if header[0] == "Member" and len(header) == 4:
        widths, numeric = [76, 166, 185, W - 427], {3}
    elif header[0] == "Member":
        widths, numeric = [300, 120, W-420], {2}
    elif header[0] == "Variant":
        widths, numeric = [119, 102, 168, W - 389], {1, 2, 3}
    else:
        widths, numeric = [143, 83, 62, W - 288], {1, 2}
    cells = []
    for r, row in enumerate(rows):
        private = any("private leaderboard" in c for c in row)
        out = []
        for col, value in enumerate(row):
            cell_style = ParagraphStyle(
                f"cell-{r}-{col}", parent=st["table"],
                fontName="SansBold" if r == 0 or private else "Sans",
                textColor=BLUE if r == 0 or private else INK,
                alignment=TA_RIGHT if col in numeric else TA_LEFT,
            )
            out.append(Paragraph(inline(value), cell_style))
        cells.append(out)
    t = Table(cells, colWidths=widths, repeatRows=1, hAlign="LEFT")
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BACKGROUND", (0, 0), (-1, 0), PALE),
        ("LINEBELOW", (0, 0), (-1, 0), .7, ACCENT),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LINEBELOW", (0, 1), (-1, -1), .3, RULE),
    ]
    if header[0] in ("Evaluation", "Variant"):
        commands += [("TOPPADDING", (0, 0), (-1, -1), 3.5),
                     ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5)]
    for i in range(2, len(rows), 2):
        commands.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f7f9fa")))
    t.setStyle(TableStyle(commands))
    return t


def txt(d, x, y, text, size=8, bold=False, color=BLUE, anchor="middle"):
    d.add(String(x, y, text, fontName="SansBold" if bold else "Sans",
                 fontSize=size, fillColor=color, textAnchor=anchor))


def arrow(d, points, color=ZERO, width=.85):
    for (x1, y1), (x2, y2) in zip(points, points[1:]):
        d.add(Line(x1, y1, x2, y2, strokeColor=color, strokeWidth=width))
    (x1, y1), (x2, y2) = points[-2:]
    if x1 == x2:
        sign = 1 if y2 > y1 else -1
        verts = [x2, y2, x2-2.5, y2-sign*4, x2+2.5, y2-sign*4]
    else:
        verts = [x2, y2, x2-4, y2-2.5, x2-4, y2+2.5]
    d.add(Polygon(verts, fillColor=color, strokeColor=None))


def pipeline():
    d = Drawing(W, 225)
    # Group containers and individual model boxes use the same embedded sans font.
    for y, h, title, fill in [(88, 111, "Fine-tuned", PALE),
                              (20, 59, "Zero-shot", colors.HexColor("#f3f5f6"))]:
        d.add(Rect(47, y, 132, h, rx=5, ry=5, fillColor=fill, strokeColor=RULE))
        txt(d, 113, y+h-11, title, 7.1, bold=True)
    for name, y, zero in [
        ("OpenAI Whisper v2b", 165, False), ("OpenAI Whisper s1", 146, False),
        ("OpenAI Whisper dev10", 127, False), ("OpenAI Whisper turbo", 108, False),
        ("Meta omniASR", 89, False), ("NVIDIA Parakeet", 44, True),
        ("Alibaba Qwen3-ASR", 25, True),
    ]:
        d.add(Rect(57, y, 112, 16, rx=3, ry=3, fillColor=colors.white,
                   strokeColor=ZERO if zero else BLUE, strokeWidth=.6))
        txt(d, 113, y+4.5, name, 7.6)
    # Audio feeds the member groups; only the Whisper trio enters ROVER3.
    d.add(Rect(0, 113, 33, 30, rx=4, ry=4, fillColor=PALE, strokeColor=RULE))
    txt(d, 16.5, 125, "Audio", 7.8, bold=True)
    arrow(d, [(33, 128), (47, 128)])
    arrow(d, [(39, 128), (39, 54), (47, 54)])
    for y in (173, 154, 135):
        d.add(Line(169, y, 193, y, strokeColor=BLUE, strokeWidth=.7))
    d.add(Line(193, 135, 193, 173, strokeColor=BLUE, strokeWidth=.7))
    arrow(d, [(193, 157), (204, 157)], BLUE)
    d.add(Rect(204, 129, 65, 60, rx=5, ry=5, fillColor=PALE, strokeColor=BLUE))
    txt(d, 236.5, 177, "ROVER3", 8.5, bold=True)
    txt(d, 236.5, 165, "v2b · s1 · dev10", 5.9)
    txt(d, 236.5, 153, "equal weights", 6.7)
    txt(d, 236.5, 141, "medoid pivot", 6.7)
    # Whisper direct votes take a separate upper path, not the ROVER output.
    arrow(d, [(193, 173), (193, 213), (312, 213), (312, 192)], BLUE)
    txt(d, 253, 217, "Direct: 0.25 / 0.25 / 0", 6.7)
    # Turbo, Omni and zero-shot members contribute directly to CN.
    for y in (116, 97, 52, 33):
        d.add(Line(169, y, 277, y, strokeColor=ZERO, strokeWidth=.7))
    d.add(Line(277, 33, 277, 116, strokeColor=ZERO, strokeWidth=.7))
    arrow(d, [(277, 116), (277, 139), (284, 139)], ZERO)
    arrow(d, [(269, 157), (284, 157)], ACCENT)
    d.add(Rect(284, 130, 57, 62, rx=5, ry=5,
               fillColor=colors.HexColor("#e7f3f2"), strokeColor=ACCENT))
    txt(d, 312.5, 178, "CN fusion", 8, bold=True)
    txt(d, 312.5, 165, "pivot: 1", 6.9)
    txt(d, 312.5, 153, "margin: 0.3", 6.5)
    txt(d, 312.5, 141, "temp.: 1", 6.9)
    arrow(d, [(341, 157), (351, 157)], ACCENT)
    d.add(Rect(351, 135, 88, 44, rx=5, ry=5, fillColor=PALE, strokeColor=RULE))
    txt(d, 395, 163, "Post-processing", 7.4, bold=True)
    txt(d, 395, 148, "I → iprotect → apos", 6.7)
    arrow(d, [(439, 157), (446, 157)], ACCENT)
    d.add(Rect(446, 139, 47, 36, rx=5, ry=5, fillColor=PALE, strokeColor=RULE))
    txt(d, 469.5, 155, "Transcript", 6.7, bold=True)
    return d


def wer_chart():
    values = []
    source = (ROOT/"docs/miami-member-metrics.md").read_text(encoding="utf8")
    labels = {"v2b_s0": "v2b", "v2b_s1": "s1", "v2b_dev10": "dev10",
              "turbo_ft": "turbo", "omni": "Omni", "qwen": "Qwen3-ASR",
              "parakeet": "Parakeet", "ROVER3": "ROVER3", "CN": "CN"}
    display = {"v2b":"OpenAI Whisper v2b", "s1":"OpenAI Whisper s1",
               "dev10":"OpenAI Whisper dev10", "turbo":"OpenAI Whisper turbo",
               "Omni":"Meta omniASR", "Qwen3-ASR":"Alibaba Qwen3-ASR",
               "Parakeet":"NVIDIA Parakeet", "ROVER3":"ROVER3", "CN":"CN ensemble"}
    for line in source.splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells[0] in labels:
            values.append((labels[cells[0]], float(cells[2])*100))
    values.sort(key=lambda v: v[1])
    assert len(values) == 9
    d = Drawing(W, 215)
    x, y0, chart_w = 144, 35, 306
    for tick in range(0, 36, 5):
        xx = x + chart_w*tick/35
        d.add(Line(xx, y0, xx, 192, strokeColor=RULE, strokeWidth=.5))
        txt(d, xx, 21, str(tick)+"%", 7, color=MUTED)
    txt(d, x+chart_w/2, 3, "Word error rate (%) · lower is better", 7, color=MUTED)
    for i, (label, value) in enumerate(values):
        y = 179-i*17
        fill = ACCENT if label == "CN" else (
            LIGHT_ACCENT if label == "ROVER3" else ZERO if label in ("Parakeet", "Qwen3-ASR") else BLUE)
        txt(d, x-9, y+2, display[label], 7.8, bold=label == "CN", anchor="end")
        d.add(Rect(x, y, chart_w*value/35, 11, fillColor=fill, strokeColor=None))
        txt(d, x+chart_w*value/35+5, y+1, f"{value:.2f}%", 7.7,
            bold=label == "CN", color=ACCENT if label == "CN" else INK, anchor="start")
    for x0, fill, label in [(91, BLUE, "Fine-tuned"), (208, ZERO, "Zero-shot"),
                             (322, LIGHT_ACCENT, "Ensemble")]:
        d.add(Rect(x0, 204, 7, 7, fillColor=fill, strokeColor=None))
        txt(d, x0+11, 204, label, 7.4, color=MUTED, anchor="start")
    return d


def save_svg(drawing, path):
    """Outline text with the PDF font for a compact, portable vector figure."""
    renderSVG.drawToFile(drawing, str(path))
    ns = "http://www.w3.org/2000/svg"
    ET.register_namespace("", ns)
    root = ET.fromstring(path.read_text(encoding="utf8"))
    fonts = {name: OpenTypeFont(ROOT/"assets/fonts"/file) for name,file in
             [("Sans","DejaVuSans.ttf"),("SansBold","DejaVuSans-Bold.ttf")]}
    for parent in root.iter():
        for child in list(parent):
            if child.tag != "{"+ns+"}text":
                continue
            properties = dict(re.findall(r"([\w-]+):\s*([^;]+)",child.get("style","")))
            font = fonts[properties["font-family"]]
            size = float(properties["font-size"].removesuffix("px"))
            scale = size/font["head"].unitsPerEm
            cmap, glyph_set = font.getBestCmap(), font.getGlyphSet()
            transform = child.get("transform","") + f" translate({child.get('x','0')},{child.get('y','0')}) scale({scale}, {-scale})"
            group = ET.Element("{"+ns+"}g", {"transform":transform,
                "style":";".join(k+":"+v for k,v in properties.items() if not k.startswith("font-"))})
            text = "".join(child.itertext())
            ET.SubElement(group,"{"+ns+"}title").text = text
            cursor = 0
            for char in text:
                name = cmap[ord(char)]
                pen = SVGPathPen(glyph_set)
                glyph_set[name].draw(pen)
                commands = pen.getCommands()
                if commands:
                    ET.SubElement(group,"{"+ns+"}path",{"d":commands,"transform":f"translate({cursor},0)"})
                cursor += font["hmtx"][name][0]
            index = list(parent).index(child)
            parent.remove(child)
            parent.insert(index,group)
    path.write_text(ET.tostring(root,encoding="unicode"),encoding="utf8",newline="\n")


def header(st):
    name = Paragraph('<font size="17"><b>Victor Callejas Fuentes</b></font><br/>'
                     'Data scientist · Alicante, Spain<br/>'
                     '<link href="https://www.linkedin.com/in/victor-callejas-fuentes/" '
                     'color="#137f82">LinkedIn ↗</link>', ParagraphStyle(
                         "Profile", parent=st["body"], leading=21, spaceAfter=0))
    profile = Table([[Image(str(ROOT/"assets/public/portrait.png"), width=78, height=78), name]],
                    colWidths=[94, W-94])
    profile.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    return [
        Paragraph("Lost in Transcription", ParagraphStyle(
            "Title", parent=st["body"], fontName="SansBold", fontSize=21,
            leading=26, textColor=BLUE, spaceAfter=5)),
        Paragraph("SPANISH–ENGLISH · SUBMISSION 3378 · 30 OCTOBER 2026", st["small"]),
        Spacer(1, 6), profile, Spacer(1, 12), StatTiles(), Spacer(1, 6),
    ]


def main():
    CODE_QA.clear()
    register_fonts()
    st = styles()
    drawings = {"ensemble": pipeline(), "miami-wer": wer_chart()}
    for name, drawing in drawings.items():
        save_svg(drawing, ROOT/"docs/figures"/(name+".svg"))
    story = header(st)
    lines = (ROOT/"docs/solution-documentation.md").read_text(encoding="utf8").splitlines()
    i = next(i for i, v in enumerate(lines) if v.startswith("## 1."))
    question = 0
    pending_models_heading = None
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        if line.startswith("## "):
            question = int(re.match(r"## (\d+)\.", line)[1])
            if question in (4, 5, 6, 9):
                story.append(PageBreak())
            story.append(Paragraph(inline(line[3:]), st["h2"]))
            i += 1
        elif line == "### At a glance":
            i += 1
            values = []
            while i < len(lines) and not lines[i].startswith("### "):
                if lines[i].startswith("- "):
                    values.append(lines[i][2:])
                i += 1
            story.append(panel(values, st))
        elif line.startswith("### ") and question == 5:
            # Keep each caption, untouched code and explanation as one visual unit.
            title = line[4:]
            i += 1
            while not lines[i].strip():
                i += 1
            caption = lines[i]
            i += 1
            while not lines[i].startswith(chr(96)*3):
                i += 1
            i += 1
            code = []
            while not lines[i].startswith(chr(96)*3):
                code.append(lines[i])
                i += 1
            i += 1
            while i < len(lines) and not lines[i].strip():
                i += 1
            explanation = []
            while i < len(lines) and lines[i].strip() and not lines[i].startswith("#"):
                explanation.append(lines[i])
                i += 1
            story.append(KeepTogether([
                Paragraph(inline(title), st["h3"]),
                Paragraph(inline(caption), st["codecaption"]),
                CodeBlock("\n".join(code)), Spacer(1, 9),
                Paragraph(inline(" ".join(explanation)), st["body"]), Spacer(1, 6),
            ]))
        elif line == "### Models" and question == 3:
            pending_models_heading = Paragraph("Models", st["h3"])
            i += 1
        elif line.startswith("### "):
            story.append(Paragraph(inline(line[4:]), st["h3"]))
            i += 1
        elif line.startswith("!["):
            name = re.search(r"figures/([^.]+)", line)[1]
            caption = re.match(r"!\[(.*?)\]", line)[1]
            story += [drawings[name], Paragraph(inline(caption), st["caption"])]
            i += 1
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                row = [v.strip() for v in lines[i].strip("|").split("|")]
                if not all(re.fullmatch(r"[:\- ]+", v) for v in row):
                    rows.append(row)
                i += 1
            content = [table(rows, st), Spacer(1, 8)]
            if pending_models_heading is not None:
                content.insert(0, pending_models_heading)
                pending_models_heading = None
            story.append(KeepTogether(content))
        elif line.startswith("- "):
            values = []
            while i < len(lines) and (lines[i].startswith("- ") or not lines[i].strip()):
                if lines[i].startswith("- "):
                    values.append(lines[i][2:])
                i += 1
            story.append(bullets(values, st))
        else:
            values = [line]
            i += 1
            while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", "|", "![", "- ")):
                values.append(lines[i])
                i += 1
            style = st["small"] if question == 4 or line.startswith("Reproduction commands") else st["body"]
            story.append(Paragraph(inline(" ".join(values)), style))
    out = ROOT/"output/pdf/solution-documentation.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)

    def page(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(ACCENT)
        canvas.setLineWidth(.7)
        canvas.line(50, 816, A4[0]-50, 816)
        if doc.page > 1:
            canvas.setFont("Sans", 7)
            canvas.setFillColor(MUTED)
            canvas.drawString(50, 823, "LOST IN TRANSCRIPTION · SP-EN")
            canvas.drawRightString(A4[0]-50, 823, "SUBMISSION 3378")
        canvas.setFont("Sans", 7)
        canvas.setFillColor(MUTED)
        canvas.drawString(50, 24, "Victor Callejas Fuentes · Solution documentation · v5")
        canvas.drawRightString(A4[0]-50, 24, f"{doc.page:02d}")
        canvas.restoreState()

    document = BaseDocTemplate(
        str(out), pagesize=A4, leftMargin=50, rightMargin=50,
        topMargin=42, bottomMargin=43,
        title="SP-EN Winner Solution Documentation - Submission 3378 - v5",
        author="Victor Callejas Fuentes",
    )
    content = Frame(50, 43, W, A4[1]-85, leftPadding=0, rightPadding=0,
                    topPadding=0, bottomPadding=0, id="Content")
    document.addPageTemplates(PageTemplate(id="Main", frames=[content], onPage=page))
    document.build(story)
    (ROOT/"runs").mkdir(exist_ok=True)
    (ROOT/"runs/documentation-design-code-qa.json").write_text(
        json.dumps(CODE_QA, indent=2)+"\n", encoding="utf8")
    import pypdfium2
    pages = ROOT/"output/page-previews-v5"
    pages.mkdir(exist_ok=True)
    rendered = []
    with pypdfium2.PdfDocument(out) as pdf:
        for number, pdf_page in enumerate(pdf, 1):
            image = pdf_page.render(scale=1.7).to_pil().convert("RGB")
            target = pages/f"page-{number:02d}.png"
            image.save(target)
            rendered.append(target.name)
    for old in pages.glob("page-*.png"):
        if re.fullmatch(r"page-\d{2}\.png", old.name) and old.name not in rendered:
            assert old.parent.resolve() == pages.resolve()
            old.unlink()
    print(out)


if __name__ == "__main__":
    main()
