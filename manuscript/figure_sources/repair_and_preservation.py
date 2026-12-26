"""Draw the CoRe opening figure from the two existing result tables.

Run from any directory: python3 path/to/repair_and_preservation.py
Requires ReportLab (including its bundled Bitstream Vera regular and bold fonts).
The only output is manuscript/figures/fig1_repair_and_preservation.pdf.
All dimensions below are PDF points (1/72 inch); the axes show counts, not rates.
"""

from hashlib import sha256
from pathlib import Path
import re

import reportlab
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


ROOT = Path(__file__).resolve().parents[2]
YEAR_SOURCE = ROOT / "paper/CoRe-Supplementary-Technical-Report.tex"
DIRECTOR_SOURCE = ROOT / "manuscript/tables/conflictcounts.tex"
OUTPUT = ROOT / "manuscript/figures/fig1_repair_and_preservation.pdf"


def read_source(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Bound source differs; review the table before plotting: {path.name}")
    return raw.decode("utf-8")


def table_inputs():
    report = read_source(YEAR_SOURCE, "c99d020649f94675b21d0904dafe7216149a06d0853acf338d1e12fd832b26ce")
    table = report.split(r"\label{report-year-reference-groups}", 1)[1].split(r"\end{longtable}", 1)[0]
    cells = {}
    for group, condition, correct, size in re.findall(
        r"^(Middle|First or last) & ([OWS]) & (\d+)/(\d+) &", table, re.MULTILINE
    ):
        if (group, condition) in cells:
            raise ValueError("Duplicate group in the year table")
        cells[group, condition] = int(correct), int(size)
    groups = ("Middle", "First or last")
    correct_counts = [sum(cells[g, c][0] for g in groups) for c in "OWS"]
    ranges, = {sum(cells[g, c][1] for g in groups) for c in "OWS"}
    middle_rule, = {cells["Middle", c][1] for c in "OWS"}

    directors = read_source(DIRECTOR_SOURCE, "f6db25559bd3611a7ea5e4f971498d8d4ec4d1d8854ccd9104e57a5d7861f2de")
    # The first two columns are exact-name targets. The last two are surrogate controls.
    counts, = re.findall(r"^\s*DeepSeek-V4-Pro & (\d+)/(\d+) & (\d+)/(\d+) &", directors, re.MULTILINE)
    standard, n_standard, evidence, n_evidence = map(int, counts)
    if n_standard != n_evidence:
        raise ValueError("Prompt conditions have different denominators")
    return ranges, correct_counts, middle_rule, n_standard, [standard, evidence]


def render():
    ranges, correct, middle, films, replaced = table_inputs()
    bundled = Path(reportlab.__file__).parent / "fonts"
    for name, filename in [("Vera", "Vera.ttf"), ("VeraBold", "VeraBd.ttf")]:
        pdfmetrics.registerFont(TTFont(name, str(bundled / filename)))
    canvas = Canvas(str(OUTPUT), pagesize=(240, 119), invariant=True, initialFontName="Vera")
    canvas.setTitle("Movies: correct years relative to the middle-year rule and directed rewrites")
    canvas.setAuthor("")
    ink, annotation, grid = "#162B38", "#415866", "#D6DFE3"
    blue, rust = "#2D607D", "#A85432"

    def label(x, y, value, *, align="left", weight="Vera", size=7.65, color=ink):
        canvas.setFont(weight, size)
        canvas.setFillColor(HexColor(color))
        drawer = {"left": canvas.drawString, "right": canvas.drawRightString,
                  "center": canvas.drawCentredString}[align]
        drawer(x, y, str(value))

    def stroke(x1, y1, x2, y2, color, width):
        canvas.setStrokeColor(HexColor(color))
        canvas.setLineWidth(width)
        canvas.line(x1, y1, x2, y2)

    # Independent zero-based count scales. Differences use the rule, not the
    # original-name condition, as the baseline in every row.
    label(0, 111, f"(a) Correct release years out of {ranges}", weight="VeraBold", size=8.8)
    label(0, 98, "Condition", color=annotation)
    label(63, 98, f"Middle year: {middle}", color=annotation)
    label(188, 98, "DeepSeek", align="right", size=7.5, weight="VeraBold")
    label(238, 98, "vs. rule", align="right", size=7.5, weight="VeraBold")
    x, width = 63, 106
    for i, (name, value) in enumerate(zip(("Original", "English words", "Syllables"), correct)):
        y = 84 - 13*i
        label(0, y, name)
        canvas.setFillColor(HexColor("#EAF0F3"))
        canvas.rect(x, y-1, width, 8, fill=1, stroke=0)
        canvas.setFillColor(HexColor(blue))
        canvas.rect(x, y-1, width*value/ranges, 8, fill=1, stroke=0)
        label(187, y, value, align="right", weight="VeraBold", size=8.15)
        label(237, y, f"{value-middle:+d}".replace("-", "−"), align="right",
              weight="VeraBold", size=8.5, color=blue if value>middle else rust)
    anchor = x + width*middle/ranges
    stroke(anchor, 55, anchor, 94, "#FFFFFF", 2.25)
    canvas.setDash([2, 1])
    stroke(anchor, 55, anchor, 94, ink, .95)
    canvas.setDash([])
    stroke(0, 50.5, 239, 50.5, grid, .7)
    label(0, 38, f"(b) Edits naming the actual director ({films} films)",
          weight="VeraBold", size=8.35)
    for i, (name, value) in enumerate(zip(("Standard prompt", "Table-evidence prompt"), replaced)):
        y = 21 - i*15
        label(0, y, name)
        canvas.setFillColor(HexColor("#F5ECE8"))
        canvas.rect(104, y-1, 106, 8, fill=1, stroke=0)
        canvas.setFillColor(HexColor(rust))
        canvas.rect(104, y-1, 106*value/films, 8, fill=1, stroke=0)
        label(237, y, value, align="right", weight="VeraBold", size=8.15)
    canvas.showPage()
    canvas.save()
    print(f"{OUTPUT.name}: years {correct}/{ranges}; middle {middle}; directors {replaced}/{films}")


if __name__ == "__main__":
    render()
