#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build 论文初稿_汇总终版.docx from 论文初稿_汇总终版.md with native Word equations (OMML).
Round-7 new file (copy of _build_docx_轮6.py with round-7 paths). Inline $...$ / \\(...\\) and display \\[...\\] are converted
LaTeX -> MathML (latex2mathml) -> OMML (round3_mathml_to_omml.py)."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round3_mathml_to_omml import latex_to_omml

from docx import Document
from docx.shared import Pt, Cm, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml.ns import qn
from lxml import etree as LET


def to_lxml(el):
    import xml.etree.ElementTree as ET
    return LET.fromstring(ET.tostring(el))

BASE = Path("/workspace/turbofan-audit-paper")
md_path = BASE / "论文初稿_汇总终版.md"
out_path = BASE / "论文初稿_汇总终版.docx"
assert not out_path.exists(), "refuse to overwrite"

lines = md_path.read_text(encoding="utf-8").splitlines()
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
for m in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, m, Cm(2.5))

stats = {"inline": 0, "display": 0, "fail": []}


def set_run_font(run, size=11, bold=False, italic=False, east_asia="宋体", ascii_font="Times New Roman"):
    run.bold = bold
    run.italic = italic
    run.font.size = Pt(size)
    run.font.name = ascii_font
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.get_or_add_rFonts()
    rFonts.set(qn("w:ascii"), ascii_font)
    rFonts.set(qn("w:hAnsi"), ascii_font)
    rFonts.set(qn("w:eastAsia"), east_asia)


style = doc.styles["Normal"]
style.font.name = "Times New Roman"
style.font.size = Pt(11)
style._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
style.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
style.paragraph_format.space_after = Pt(6)

TOKEN = re.compile(r"(\$[^$\n]+\$|\\\(.*?\\\)|\*\*[^*]+\*\*|`[^`]+`)")


def clean_text(t):
    return t.replace("**", "")


def add_inline(p, text, size=11, bold=False, italic=False):
    for part in TOKEN.split(text):
        if not part:
            continue
        latex = None
        if part.startswith("$") and part.endswith("$") and len(part) > 2:
            latex = part[1:-1]
        elif part.startswith("\\(") and part.endswith("\\)"):
            latex = part[2:-2]
        elif part.startswith("\\\\(") and part.endswith("\\\\)"):
            latex = part[3:-3]
        if latex is not None:
            try:
                p._p.append(to_lxml(latex_to_omml(latex)))
                stats["inline"] += 1
                continue
            except Exception as e:  # fallback to plain text
                stats["fail"].append((latex, repr(e)))
                part = latex
        b = bold or (part.startswith("**") and part.endswith("**"))
        txt = clean_text(part).replace("`", "")
        if txt.startswith("`") and txt.endswith("`") and len(txt) > 1:
            txt = txt[1:-1]
        run = p.add_run(txt)
        set_run_font(run, size=size, bold=b, italic=italic)


def add_para(text, *, size=11, bold=False, italic=False, align=None, first_indent=None):
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    if first_indent is not None:
        p.paragraph_format.first_line_indent = first_indent
    add_inline(p, text, size=size, bold=bold, italic=italic)
    return p


def add_heading_custom(text, level):
    sizes = {1: 16, 2: 14, 3: 12}
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12 if level <= 2 else 8)
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run(text.replace("`", ""))
    set_run_font(run, size=sizes.get(level, 12), bold=True, east_asia="黑体")


def add_table(header, rows):
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.style = "Table Grid"
    for j, h in enumerate(header):
        c = t.cell(0, j); c.text = ""
        add_inline(c.paragraphs[0], h.replace("`", ""), size=8.5, bold=True)
    for i, row in enumerate(rows):
        for j in range(len(header)):
            c = t.cell(i + 1, j); c.text = ""
            add_inline(c.paragraphs[0], row[j] if j < len(row) else "", size=8.5)
    doc.add_paragraph()


def add_display(latex):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    try:
        p._p.append(to_lxml(latex_to_omml(latex, display=True)))
        stats["display"] += 1
    except Exception as e:
        stats["fail"].append((latex, repr(e)))
        add_inline(p, latex)


i = 0
while i < len(lines):
    raw = lines[i].rstrip()
    m = re.match(r"^!\[(.*?)\]\((.*?)\)", raw)
    if m:
        fp = BASE / m.group(2)
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(fp), width=Inches(6.4))
        i += 1; continue
    if raw.startswith("---"):
        i += 1; continue
    if raw.startswith("#"):
        lvl = len(raw) - len(raw.lstrip("#"))
        add_heading_custom(raw[lvl:].strip(), lvl)
        i += 1; continue
    if raw.startswith("|"):
        block = []
        while i < len(lines) and lines[i].strip().startswith("|"):
            block.append(lines[i].strip()); i += 1
        rows = [[c.strip() for c in r.strip("|").split("|")] for r in block
                if not re.match(r"^\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?$", r)]
        if rows:
            add_table(rows[0], rows[1:])
        continue
    if raw.strip() == "\\[":
        buf = []; i += 1
        while i < len(lines) and lines[i].strip() != "\\]":
            buf.append(lines[i].strip()); i += 1
        add_display(" ".join(buf))
        i += 1; continue
    if not raw.strip():
        i += 1; continue
    if raw.startswith("*") and raw.endswith("*") and not raw.startswith("**"):
        add_para(raw.strip("*"), italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)
        i += 1; continue
    if re.match(r"^\d+\.\s", raw) or raw.startswith("- "):
        add_para(raw, first_indent=Cm(0.5)); i += 1; continue
    add_para(raw, first_indent=None if raw.startswith("**图") else Cm(0.74))
    i += 1

doc.save(out_path)
print("wrote", out_path, stats)
