"""Retitle two archived plots without redrawing observations.

Run with Python 3, pypdf and reportlab. Preserve all plotted paths, intervals,
data labels and axes. Only explicitly named text operators are replaced.
"""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import reportlab
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from pypdf import PdfReader, PdfWriter
from pypdf.generic import ArrayObject

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "results/figures"
FONTDIR = Path(reportlab.__file__).parent / "fonts"
for font, filename in [("Vera", "Vera.ttf"), ("VeraB", "VeraBd.ttf")]:
    pdfmetrics.registerFont(TTFont(font, str(FONTDIR / filename)))


def relabel(filename, digest, replacements):
    data = (SOURCE / filename).read_bytes()
    assert sha256(data).hexdigest() == digest
    out = PdfWriter()
    page = out.add_page(PdfReader(BytesIO(data)).pages[0])
    stream = page.get_contents()
    ops = stream.operations
    overlay = BytesIO()
    canvas = Canvas(overlay, pagesize=tuple(map(float, page.mediabox[2:])), invariant=True)
    canvas.setFillColorRGB(.14, .18, .22)
    changed = []
    for i, (args, op) in enumerate(ops):
        if op != b"TJ":
            continue
        text = "".join(s for s in args[0] if isinstance(s, str))
        if text not in replacements:
            continue
        assert ops[i-4][1] == b"cm" and ops[i-2][1] == b"Tf"
        x, y = map(float, ops[i-4][0][-2:])
        new, anchor, size = replacements[text]
        canvas.setFont("VeraB" if ops[i-2][0][0] == "/F2" else "Vera", size)
        if anchor == "right":
            canvas.drawRightString(83, y, new)
        elif anchor == "center":
            canvas.drawCentredString(162, y, new)
        else:
            canvas.drawString(x, y, new)
        ops[i] = ([ArrayObject()], b"TJ")
        changed.append(text)
    assert sorted(changed) == sorted(replacements)
    canvas.save()
    stream.operations = ops
    page.replace_contents(stream)
    page.merge_page(PdfReader(overlay).pages[0])
    saved = page.extract_text()
    for old, (new, _, _) in replacements.items():
        assert new in saved, new
    out.write(ROOT / "manuscript/figures" / filename)
    print(filename, len(changed), "labels")


if __name__ == "__main__":
    relabel("fig4_near_entity.pdf", "b5d4e21daa18d5c125e028179c95edb94ce48ba622b8525f87ece263be8dcf42", {
        "Rate of matching rewrites": ("Proportion of targets", "center", 6.8),
        "Attribute rewrites": ("Directed rewrites", "left", 6.4),
        "Name restoration": ("Name restorations", "left", 6.4),
        "Film, other director": ("Film director", "right", 6.4),
        "Hospital, other city": ("Hospital city", "right", 6.4),
        "Brewery, other city": ("Brewery city", "right", 6.4),
        "Film title, one letter off": ("Film title", "right", 6.4),
        "Hospital name, one letter off": ("Hospital name", "right", 6.4),
        "Brewery name, one letter off": ("Brewery name", "right", 6.4),
    })
    relabel("fig6_scale.pdf", "68d003aa98f97b80328f3db70e3826351896a194c2258a2b0ce86a289147c244", {
        "Words surrogate": ("Word-based names", "left", 5.35),
        "Syllable surrogate": ("Syllable-based names", "left", 4.85),
    })
