"""Build the submission PDF: outputs/submission.pdf (< 1 MB).

Pages: title + method + results table (portrait); one composite per image (landscape, the JPEGs from
visualize.py embedded as JPEG); Problem Statement 2 from docs/PS2_architecture.md (portrait, Consolas for
the diagram); limitations. Counts in the results table are read from docs/results.csv. The finished PDF is
copied to docs/submission.pdf (tracked) once the size and JPEG checks pass.
Run (after visualize.py):  .venv\\Scripts\\python.exe build_pdf.py
"""
import os
import re
import csv
import shutil
import datetime
from xml.sax.saxutils import escape

from reportlab import rl_config
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.fonts import addMapping
from reportlab.platypus import (BaseDocTemplate, Frame, PageTemplate, NextPageTemplate, PageBreak, Paragraph,
                                Spacer, Table, TableStyle, Preformatted, Image, ListFlowable, ListItem)

from loader import ROOT

OUT_PDF = os.path.join(ROOT, "outputs", "submission.pdf")
DOCS_PDF = os.path.join(ROOT, "docs", "submission.pdf")         # tracked copy, written after the checks pass
VIS_DIR = os.path.join(ROOT, "outputs", "vis")
CSV_PATH = os.path.join(ROOT, "docs", "results.csv")
PS2_MD = os.path.join(ROOT, "docs", "PS2_architecture.md")
MAX_BYTES = 1_000_000
rl_config.useA85 = 0          # store image bytes raw (ASCII85 text encoding would add 25%)
FONTS = r"C:\Windows\Fonts"
GITHUB = "https://github.com/mohanv2005/CAD-Real-Inspection"
NAME, REG_NO = "D MOHAN SIMHA VARMA", "23BCE9229"
TITLE = "CAD vs Real Image Component Inspection - VizExperts Applied AI Developer Intern Assignment"

IMAGES = [("tc1_bg", "TC1 BG_00", "TC1 BG_00 (unmodified reference photo): all 14 checkable parts PRESENT."),
          ("tc1_ti", "TC1 TestImage", "TC1 TestImage: bolt 24 and washer 10 painted out -> MISSING (red fill); "
                                       "all other parts PRESENT."),
          ("tc1_ti2", "TC1 TestImage2", "TC1 TestImage2: rotated, blurred bolt 24 pasted back -> PRESENT; "
                                         "washer 10 UNCERTAIN (weak outline evidence)."),
          ("tc1_ti3", "TC1 TestImage3", "TC1 TestImage3: bolt 25 scribbled over -> UNCERTAIN (orange); "
                                         "all other parts PRESENT."),
          ("tc2_bg", "TC2 BG_00", "TC2 BG_00: top bolts 30, 31 MISSING (empty holes); bottom bolts 28, 29 "
                                   "PRESENT.")]
FINDINGS = {"tc1_bg": "All parts present (reference image)",
            "tc1_ti": "IDs 24 (bolt) and 10 (washer) MISSING: painted out",
            "tc1_ti2": "ID 24 (rotated, blurred bolt) PRESENT; ID 10 (washer) UNCERTAIN: weak outline",
            "tc1_ti3": "ID 25 UNCERTAIN: bolt scribbled over",
            "tc2_bg": "IDs 30, 31 (top bolts) MISSING: empty holes; 28, 29 PRESENT"}
# statuses the findings text claims; checked against results.csv so the text cannot drift from the data
CLAIMS = {"tc1_ti": {24: "MISSING", 10: "MISSING"}, "tc1_ti2": {24: "PRESENT", 10: "UNCERTAIN"},
          "tc1_ti3": {25: "UNCERTAIN"}, "tc2_bg": {30: "MISSING", 31: "MISSING", 28: "PRESENT", 29: "PRESENT"}}

METHOD = [
    "Each test case provides a CAD render, a component-ID mask and a JSON name map. A component is "
    "<i>checkable</i> if its largest mask region is at least 3 px thick; the rest (1-px render slivers) are "
    "NOT_CHECKABLE. For each checkable part, the mask outline is laid over the real photo and the image "
    "gradient is measured across the outline, normalised by the gradient in a ring around the part, so it "
    "does not depend on lighting contrast. The outline is searched over small shifts (±8 px; for hex bolts "
    "±4 px plus 0–55° rotation), and hex bolts are scored on their corners. Decisions:",
    ["no structure inside the region → MISSING;",
     "hex corners at the level of an empty hole → MISSING;",
     "outline evidence above the setup's threshold (0.9 × the weakest part in its reference image) → PRESENT;",
     "a covered bolt surface or weak evidence → UNCERTAIN."],
    "Thresholds are calibrated once per setup (camera and lighting) on a known-good reference image, as on a "
    "real inspection station. Classical OpenCV/numpy only, no machine learning.",
]

LIMITATIONS = [
    "<b>Circular calibration.</b> Thresholds are set from the same images that are scored (TC1 BG_00; TC2 "
    "bolts 28–31). The results show that the evidence separates present from missing parts on these images; "
    "they are not an accuracy estimate on unseen data.",
    "<b>Thresholds fitted on few examples.</b> The 0.9 slack, the 0.5 surface-texture limit and the "
    "flat-region limit were each chosen from one to four examples.",
    "<b>TC1 defects are digital edits</b> (painted out, pasted back, scribbled over), not physically removed "
    "parts. Only TC2 contains real missing bolts.",
    "<b>CAD → real only.</b> Parts in the photo that are not in the CAD model (e.g. the nut on TC1's inner "
    "left wall) are not detected.",
    "<b>Pixel-scale thresholds.</b> The 3-px checkable rule, the ring widths and the shift ranges are in "
    "pixels. They assume a similar resolution and CAD-to-photo alignment within a few pixels.",
    "<b>Single view.</b> 18 of 32 IDs in TC1 (3 hidden + 15 slivers) and 24 of 32 in TC2 (10 hidden + 14 "
    "slivers) cannot be judged from this view.",
    "<b>Hex-bolt rotation about its own axis is ignored:</b> tightened bolts stop at arbitrary angles, and "
    "the reference-image bolts are themselves rotated relative to the CAD.",
    "<b>Not implemented:</b> the ALTERED_APPEARANCE flag for TestImage2 ID 10 (pasted, blurred washer).",
]
NC_SPLIT = {"tc1": {"ABSENT_FROM_MASK": 3, "TOO_THIN": 15}, "tc2": {"ABSENT_FROM_MASK": 10, "TOO_THIN": 14}}


# --------------------------------------------------------------------------- fonts and styles

def register_fonts():
    for name, fn in (("Sans", "arial.ttf"), ("Sans-Bold", "arialbd.ttf"), ("Sans-Italic", "ariali.ttf"),
                     ("Mono", "consola.ttf")):
        pdfmetrics.registerFont(TTFont(name, os.path.join(FONTS, fn)))
    addMapping("Sans", 0, 0, "Sans")
    addMapping("Sans", 1, 0, "Sans-Bold")
    addMapping("Sans", 0, 1, "Sans-Italic")
    addMapping("Sans", 1, 1, "Sans-Bold")


def styles():
    base = ParagraphStyle("body", fontName="Sans", fontSize=10, leading=13.5, spaceAfter=5)
    return dict(
        body=base,
        small=ParagraphStyle("small", parent=base, fontSize=9, leading=11.5, spaceAfter=0),
        title=ParagraphStyle("title", parent=base, fontName="Sans-Bold", fontSize=17, leading=22, spaceAfter=10),
        h1=ParagraphStyle("h1", parent=base, fontName="Sans-Bold", fontSize=14, leading=18, spaceBefore=4,
                          spaceAfter=8),
        h2=ParagraphStyle("h2", parent=base, fontName="Sans-Bold", fontSize=11.5, leading=15, spaceBefore=8,
                          spaceAfter=5),
        caption=ParagraphStyle("caption", parent=base, fontSize=10.5, leading=14, spaceBefore=6),
        mono=ParagraphStyle("mono", fontName="Mono", fontSize=9, leading=10.6),
    )


def bullets(items, st):
    return ListFlowable([ListItem(Paragraph(t, st["body"]), leftIndent=12) for t in items],
                        bulletType="bullet", start="•", leftIndent=12, bulletFontName="Sans")


# --------------------------------------------------------------------------- markdown (headings, bold, bullets, code)

def md_inline(text):
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escape(text))


def markdown_flowables(path, st):
    lines = open(path, encoding="utf-8").read().splitlines()
    out, para, items, code, in_code = [], [], [], [], False

    def flush():
        if para:
            out.append(Paragraph(md_inline(" ".join(para)), st["body"]))
            para.clear()
        if items:
            out.append(bullets([md_inline(t) for t in items], st))
            items.clear()

    for line in lines:
        if line.startswith("```"):
            if in_code:
                out.append(Preformatted("\n".join(code), st["mono"]))
                code.clear()
            else:
                flush()
            in_code = not in_code
        elif in_code:
            code.append(line)
        elif line.startswith("# "):
            flush()
            out.append(Paragraph(md_inline(line[2:]), st["h1"]))
        elif line.startswith("## "):
            flush()
            out.append(Paragraph(md_inline(line[3:]), st["h2"]))
        elif line.startswith("- "):
            if para:
                flush()
            items.append(line[2:])
        elif line.startswith("  ") and items:
            items[-1] += " " + line.strip()
        elif not line.strip():
            flush()
        else:
            if items:
                flush()
            para.append(line.strip())
    assert not in_code, "unclosed code block in PS2 markdown"
    flush()
    return out


# --------------------------------------------------------------------------- data checks

def read_results():
    with open(CSV_PATH, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    counts, status = {}, {}
    for r in rows:
        c = counts.setdefault(r["image"], {"PRESENT": 0, "MISSING": 0, "UNCERTAIN": 0, "NOT_CHECKABLE": 0})
        c[r["status"]] += 1
        status[(r["image"], int(r["id"]))] = r["status"]
    for key, claims in CLAIMS.items():
        for sid, s in claims.items():
            assert status[(key, sid)] == s, f"findings text says {key} ID {sid} {s}, CSV says {status[(key, sid)]}"
    for case, split in NC_SPLIT.items():
        key = f"{case}_bg"
        for reason, n in split.items():
            got = sum(r["image"] == key and r["reason"] == reason for r in rows)
            assert got == n, f"{key} {reason}: CSV {got}, limitations text says {n}"
    return counts


# --------------------------------------------------------------------------- build

def build():
    register_fonts()
    st = styles()
    counts = read_results()
    pages = []

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Sans", 8)
        canvas.setFillColor(colors.grey)
        w = canvas._pagesize[0]
        canvas.drawRightString(w - 15 * mm, 8 * mm, f"page {doc.page}")
        canvas.drawString(15 * mm, 8 * mm, "CAD vs Real Image Component Inspection")
        canvas.restoreState()
        pages.append(doc.page)

    pw, ph = A4
    lw, lh = landscape(A4)
    m = 15 * mm
    doc = BaseDocTemplate(OUT_PDF, pagesize=A4, title=TITLE, author=f"{NAME} ({REG_NO})", pageCompression=1,
                          leftMargin=m, rightMargin=m, topMargin=m, bottomMargin=m)
    doc.addPageTemplates([
        PageTemplate("portrait", [Frame(m, m, pw - 2 * m, ph - 2 * m, id="p")], onPage=footer, pagesize=A4),
        PageTemplate("landscape", [Frame(m, m, lw - 2 * m, lh - 2 * m, id="l")], onPage=footer,
                     pagesize=landscape(A4)),
    ])

    story = [Paragraph(escape(TITLE), st["title"]),
             Paragraph(f"<b>Name:</b> {escape(NAME)}", st["body"]),
             Paragraph(f"<b>Reg No:</b> {escape(REG_NO)}", st["body"]),
             Paragraph(f"<b>Date:</b> {datetime.date.today():%d %B %Y}", st["body"]),
             Paragraph(f'<b>GitHub:</b> <link href="{GITHUB}" color="blue">{GITHUB}</link>', st["body"]),
             Spacer(1, 6),
             Paragraph("Problem Statement 1 - method", st["h2"]),
             Paragraph(METHOD[0], st["body"]),
             bullets(METHOD[1], st),
             Paragraph(METHOD[2], st["body"]),
             Paragraph("Problem Statement 1 - results", st["h2"])]
    head = ["Image", "P", "M", "U", "NC", "Key findings"]
    data = [[Paragraph(f"<b>{h}</b>", st["small"]) for h in head]]
    for key, label, _ in IMAGES:
        c = counts[key]
        data.append([Paragraph(label, st["small"])] +
                    [Paragraph(str(c[s]), st["small"]) for s in ("PRESENT", "MISSING", "UNCERTAIN", "NOT_CHECKABLE")] +
                    [Paragraph(escape(FINDINGS[key]), st["small"])])
    tw = pw - 2 * m
    table = Table(data, colWidths=[28 * mm, 9 * mm, 9 * mm, 9 * mm, 10 * mm, tw - 65 * mm], repeatRows=1)
    table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                               ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8")),
                               ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story += [table, Spacer(1, 4),
              Paragraph("P = PRESENT, M = MISSING, U = UNCERTAIN, NC = NOT_CHECKABLE (hidden or sliver-only "
                        "in this CAD view). Per-component results: docs/results.csv in the repository.",
                        st["small"])]

    story.append(NextPageTemplate("landscape"))
    for i, (key, label, caption) in enumerate(IMAGES, 1):
        jpg = os.path.join(VIS_DIR, f"{key}.jpg")
        img = Image(jpg)
        scale = (lw - 2 * m) / img.imageWidth
        img.drawWidth, img.drawHeight = img.imageWidth * scale, img.imageHeight * scale
        story += [PageBreak(),
                  Paragraph(f"Problem Statement 1 - result {i}/5: {label}", st["h1"]),
                  img,
                  Paragraph(escape(caption).replace("-&gt;", "→"), st["caption"])]
        if i == len(IMAGES):
            story.append(NextPageTemplate("portrait"))

    story += [PageBreak()] + markdown_flowables(PS2_MD, st)
    story += [PageBreak(), Paragraph("Problem Statement 1 - limitations", st["h1"]), bullets(LIMITATIONS, st)]
    doc.build(story)
    return max(pages)


if __name__ == "__main__":
    jpgs = [os.path.join(VIS_DIR, f"{k}.jpg") for k, _, _ in IMAGES]
    assert all(os.path.isfile(p) for p in jpgs), "run visualize.py first"
    jpg_bytes = sum(os.path.getsize(p) for p in jpgs)
    n_pages = build()
    size = os.path.getsize(OUT_PDF)
    print(f"{os.path.relpath(OUT_PDF, ROOT)}: {n_pages} pages, {size / 1024:.1f} KB "
          f"({size:,} bytes; embedded JPEGs {jpg_bytes / 1024:.1f} KB)")
    with open(OUT_PDF, "rb") as fh:
        raw = fh.read()
    n_dct = raw.count(b"/DCTDecode")
    assert n_dct == len(jpgs), f"expected {len(jpgs)} JPEG (DCTDecode) images in the PDF, found {n_dct}"
    assert size < MAX_BYTES, f"PDF is {size:,} bytes, limit {MAX_BYTES:,}"
    print(f"checks passed: < {MAX_BYTES:,} bytes; {n_dct} images embedded as JPEG (DCTDecode)")
    shutil.copyfile(OUT_PDF, DOCS_PDF)
    print(f"copied -> {os.path.relpath(DOCS_PDF, ROOT)}")
