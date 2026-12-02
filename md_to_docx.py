#!/usr/bin/env python3
"""Regenerate a .docx from one of the report markdown files.

The .docx copies of TECH_REPORT / REPORT_PLAIN are hand-exported and go stale
the moment the markdown is edited -- on 2026-10-12 both were still the
2026-09-07 export, predating all of the September and October results. This
script makes the docx a derived artefact instead, so it can be rebuilt after
any edit.

    python md_to_docx.py TECH_REPORT.md          # -> TECH_REPORT.docx
    python md_to_docx.py REPORT_PLAIN.md -o x.docx

Handles exactly what the reports use: headings, paragraphs, pipe tables,
bullet and numbered lists, blockquotes, horizontal rules, figure images with
captions, and inline bold / italic / `code`. Anything else passes through as
plain text rather than silently vanishing.
"""
from __future__ import annotations

import argparse
import io
import re
import sys
from pathlib import Path

try:
    import docx
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt, RGBColor
except ImportError:
    sys.exit("python-docx not installed. Run: python -m pip install python-docx")

PAGE_W_IN = 6.5          # letter/A4 minus 1in margins each side
MONO = "Consolas"
BODY = "Calibri"

# --- inline parsing -------------------------------------------------------
# Order matters: ** before *, and code spans win over everything inside them.
INLINE = re.compile(
    r"(?P<code>`[^`]+`)"
    r"|(?P<bold>\*\*[^*]+\*\*)"
    r"|(?P<ital>(?<!\*)\*(?!\*)[^*]+\*(?!\*))"
    r"|(?P<link>(?<!!)\[[^\]]+\]\([^)]*\))"
)


def add_runs(par, text: str) -> None:
    """Append `text` to paragraph `par`, honouring inline markdown."""
    pos = 0
    for m in INLINE.finditer(text):
        if m.start() > pos:
            par.add_run(text[pos:m.start()])
        kind = m.lastgroup
        raw = m.group()
        if kind == "code":
            r = par.add_run(raw[1:-1])
            r.font.name = MONO
            r.font.size = Pt(9.5)
            r.font.color.rgb = RGBColor(0xA0, 0x30, 0x30)
        elif kind == "bold":
            par.add_run(raw[2:-2]).bold = True
        elif kind == "ital":
            par.add_run(raw[1:-1]).italic = True
        elif kind == "link":
            label = raw[1:raw.index("]")]
            par.add_run(label).underline = True
        pos = m.end()
    if pos < len(text):
        par.add_run(text[pos:])


# --- block parsing --------------------------------------------------------
H_RE = re.compile(r"^(#{1,6})\s+(.*)$")
IMG_RE = re.compile(r"^!\[(?P<alt>.*?)\]\((?P<src>[^)]+)\)\s*$")
BULLET_RE = re.compile(r"^(?P<indent> *)[-*]\s+(?P<text>.*)$")
NUM_RE = re.compile(r"^(?P<indent> *)\d+\.\s+(?P<text>.*)$")
HRULE_RE = re.compile(r"^\s*(-{3,}|\*{3,}|_{3,})\s*$")
TSEP_RE = re.compile(r"^\s*\|?[\s:|-]+\|[\s:|-]*$")


def split_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


def convert(md_path: Path, out_path: Path) -> dict:
    lines = io.open(md_path, encoding="utf-8", newline="").read().split("\n")
    d = docx.Document()

    st = d.styles["Normal"]
    st.font.name = BODY
    st.font.size = Pt(10.5)
    st.paragraph_format.space_after = Pt(6)

    stats = {"headings": 0, "paragraphs": 0, "tables": 0, "images": 0,
             "images_missing": [], "lists": 0, "rules": 0, "quotes": 0}
    title_used = False
    i = 0
    buf: list[str] = []

    def flush():
        nonlocal buf
        if not buf:
            return
        par = d.add_paragraph()
        add_runs(par, " ".join(buf).strip())
        par.paragraph_format.space_after = Pt(8)
        stats["paragraphs"] += 1
        buf = []

    while i < len(lines):
        line = lines[i]
        s = line.rstrip()

        if not s.strip():
            flush()
            i += 1
            continue

        if m := IMG_RE.match(s):
            flush()
            src = (md_path.parent / m.group("src")).resolve()
            if src.exists():
                d.add_picture(str(src), width=Inches(PAGE_W_IN))
                d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
                stats["images"] += 1
            else:
                stats["images_missing"].append(m.group("src"))
                par = d.add_paragraph()
                r = par.add_run(f"[missing figure: {m.group('src')}]")
                r.italic = True
                r.font.color.rgb = RGBColor(0xC0, 0x00, 0x00)
            if alt := m.group("alt"):
                cap = d.add_paragraph()
                cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                add_runs(cap, alt)
                for r in cap.runs:
                    r.italic = True
                    r.font.size = Pt(9)
                cap.paragraph_format.space_after = Pt(12)
            i += 1
            continue

        if HRULE_RE.match(s):
            flush()
            par = d.add_paragraph()
            par.paragraph_format.space_before = Pt(2)
            par.paragraph_format.space_after = Pt(2)
            r = par.add_run("_" * 60)
            r.font.color.rgb = RGBColor(0xBB, 0xBB, 0xBB)
            stats["rules"] += 1
            i += 1
            continue

        if m := H_RE.match(s):
            flush()
            level, text = len(m.group(1)), m.group(2).strip()
            if level == 1 and not title_used:
                par = d.add_heading("", level=0)
                add_runs(par, text)
                title_used = True
            else:
                par = d.add_heading("", level=min(level, 4))
                add_runs(par, text)
            stats["headings"] += 1
            i += 1
            continue

        # pipe table: header row followed by a separator row
        if s.lstrip().startswith("|") and i + 1 < len(lines) \
                and TSEP_RE.match(lines[i + 1]):
            flush()
            header = split_row(s)
            body = []
            j = i + 2
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                body.append(split_row(lines[j]))
                j += 1
            ncol = max([len(header)] + [len(r) for r in body])
            tbl = d.add_table(rows=1, cols=ncol)
            tbl.style = "Light Grid Accent 1"
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            for k, cell in enumerate(tbl.rows[0].cells):
                cell.text = ""
                if k < len(header):
                    add_runs(cell.paragraphs[0], header[k])
                for r in cell.paragraphs[0].runs:
                    r.bold = True
                    r.font.size = Pt(9.5)
            for row in body:
                cells = tbl.add_row().cells
                for k, cell in enumerate(cells):
                    cell.text = ""
                    if k < len(row):
                        add_runs(cell.paragraphs[0], row[k])
                    for r in cell.paragraphs[0].runs:
                        r.font.size = Pt(9.5)
            stats["tables"] += 1
            i = j
            continue

        if s.startswith("> "):
            flush()
            par = d.add_paragraph()
            add_runs(par, s[2:])
            par.paragraph_format.left_indent = Inches(0.35)
            for r in par.runs:
                r.italic = True
            stats["quotes"] += 1
            i += 1
            continue

        if m := BULLET_RE.match(s):
            flush()
            lvl = min(len(m.group("indent")) // 2, 2)
            style = "List Bullet" if lvl == 0 else f"List Bullet {lvl + 1}"
            par = d.add_paragraph(style=style)
            add_runs(par, m.group("text"))
            stats["lists"] += 1
            i += 1
            continue

        if m := NUM_RE.match(s):
            flush()
            lvl = min(len(m.group("indent")) // 2, 2)
            style = "List Number" if lvl == 0 else f"List Number {lvl + 1}"
            par = d.add_paragraph(style=style)
            add_runs(par, m.group("text"))
            stats["lists"] += 1
            i += 1
            continue

        buf.append(s.strip())
        i += 1

    flush()
    d.save(str(out_path))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("md", help="markdown file to convert")
    ap.add_argument("-o", "--out", default=None, help="output .docx")
    a = ap.parse_args()
    md = Path(a.md).resolve()
    if not md.exists():
        sys.exit(f"no such file: {md}")
    out = Path(a.out).resolve() if a.out else md.with_suffix(".docx")
    stats = convert(md, out)
    print(f"{md.name} -> {out.name}")
    for k, v in stats.items():
        if k == "images_missing":
            if v:
                print(f"  !! MISSING FIGURES ({len(v)}): {', '.join(v)}")
        else:
            print(f"  {k:11s} {v}")


if __name__ == "__main__":
    main()
