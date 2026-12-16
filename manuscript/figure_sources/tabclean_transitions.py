"""ReportLab source for the paired Hospital figure. Run after the local paired audit."""
from collections import Counter
import csv
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
import sys

import reportlab
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

MANUSCRIPT = Path(__file__).resolve().parents[1]
PAIRS = MANUSCRIPT.parent / "data/diagnostics/paired.csv"
TABLE = MANUSCRIPT / "tables/intake_counts.tex"
OUTPUT = MANUSCRIPT / "figures/fig_tabclean_transitions.pdf"


def counts():
    data = PAIRS.read_bytes()
    if sha256(data).hexdigest() != "18410b2d10ccd6a82fe915d45062d005f03ea8fd7f4dba132236bb0f8b411713":
        raise ValueError("Check the paired cell data before redrawing.")
    rows = list(csv.DictReader(data.decode("utf-8").splitlines()))
    events = Counter(r["O"] + r["W"] for r in rows)
    gains = Counter(r["column"] for r in rows if r["O"] + r["W"] == "UR")
    if (len(rows) != len({(r["index"], r["column"]) for r in rows})
            or set(events) != {"RR", "RU", "RX", "UR", "UU"}
            or set(gains) != {"Sample", "MeasureCode"}
            or any(r["input_pair"] != "same" for r in rows if r["column"] in gains)):
        raise ValueError("Cell keys, states or gain columns changed.")
    for line in TABLE.read_text(encoding="utf-8").split("TabClean & ")[1].splitlines()[:2]:
        condition, size, errors, edits, hits, repaired, valid = re.split(
            r"\s*&\s*", line.strip(" &").split("\\")[0].strip())
        exp = Counter(r[condition] for r in rows)
        if tuple(map(int, (size, errors, edits, hits, repaired, valid))) != (
                850, len(rows), exp["R"] + exp["X"], exp["R"] + exp["X"], exp["R"], 0):
            raise ValueError("Paired outcomes do not match Table 8.")
    return events, gains


def render():
    events, gains = counts()
    both, neither = events["RR"], events["UU"]
    lost, gained = events["RU"] + events["RX"], events["UR"]
    fonts = Path(reportlab.__file__).parent / "fonts"
    for face, fn in [("CoReg", "Vera.ttf"), ("CoBold", "VeraBd.ttf")]:
        pdfmetrics.registerFont(TTFont(face, str(fonts / fn)))
    out = BytesIO()
    c = Canvas(out, pagesize=(240, 99), invariant=True, initialFontName="CoReg")
    c.setTitle("TabClean repairs on the same Hospital errors")
    c.setAuthor("")
    ink, loss, gain = "#182F3D", "#A14E2F", "#255D79"

    def label(x, y, value, size=8, bold=False, color=ink, align="left"):
        c.setFont("CoBold" if bold else "CoReg", size)
        c.setFillColor(HexColor(color))
        {"left": c.drawString, "right": c.drawRightString,
         "center": c.drawCentredString}[align](x, y, str(value))

    label(0, 89, f"Original: {both+lost}", 9, True)
    label(81, 89, f"Word-based: {both+gained}", 9, True)
    label(239, 89, f"Net: {gained-lost:+d}".replace("-", "−"), 9, True, align="right")
    label(0, 74, f"Repaired in both: {both}")
    label(239, 74, f"Unedited in both: {neither}", align="right")
    c.setStrokeColor(HexColor("#B3C2CB"))
    c.setLineWidth(.6)
    c.line(0, 67, 239, 67)
    scale = 150 / max(lost, gained)
    for y, total, title, parts, colors in [
        (45, lost, "lost", [(events["RU"], "no edit"), (events["RX"], "wrong value")],
         [loss, "#F0D7C9"]),
        (13, gained, "gained", [(gains["Sample"], "sample sizes"), (gains["MeasureCode"], "measure codes")],
         [gain, "#C3DFE8"])]:
        label(0, y+3, f"{total} {title}", 9.1, True, colors[0])
        x = 76
        for i, (n, key) in enumerate(parts):
            w = scale*n
            c.setFillColor(HexColor(colors[i]))
            c.rect(x, y, w, 14, fill=1, stroke=0)
            label(x+w/2, y+3.8, n, 8.6, True, ink if i else "#FFFFFF", "center")
            label(x+w/2, y-9.6, key, 7.5, align="center")
            x += w
    c.showPage()
    c.save()
    return out.getvalue()


if __name__ == "__main__":
    asset = render()
    if "--check" in sys.argv:
        if OUTPUT.read_bytes() != asset:
            raise SystemExit("Stale TabClean figure")
    else:
        OUTPUT.write_bytes(asset)
    print(counts())

