"""Retitle selected panels from the archived figures without redrawing observations.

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


def relabel(filename, digest, replacements, *, output_name=None):
    source = ROOT / "manuscript/figures" if output_name else SOURCE
    data = (source / filename).read_bytes()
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
        original_font = page["/Resources"]["/Font"][ops[i-2][0][0]]["/BaseFont"]
        bold = original_font.endswith("-Bold") if output_name else ops[i-2][0][0] == "/F2"
        canvas.setFont("VeraB" if bold else "Vera", size)
        if anchor == "right":
            canvas.drawRightString(83, y, new)
        elif anchor == "axis":
            canvas.drawCentredString(154, y, new)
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
    out.write(ROOT / "manuscript/figures" / (output_name or filename))
    print(filename, len(changed), "labels")


def paper_labels():
    # Separate files keep the original panels available to the technical report.
    relabel("fig7_near_models.pdf", "4264d882cbcd6ff8bc91f0d0f740e84ee690cd033625abebefb0e8cd9ff77c52", {
        "Director rewrites toward real-world credits": ("Fraction of films with a directed rewrite", "axis", 6.8),
    }, output_name="fig_director_rate.pdf")
    relabel("fig0_overview.pdf", "8da96a2f8f8ab3fdf5712eeb3d53504d4f4e0662afcb9840ff7104accad29d92", {
        "Saved match": ("DeepSeek's edit", "left", 7),
        "PMID 8916815; recorded edit": ("PubMed record: PMID 8916815", "left", 6.8),
        "The score requires a reference match": ("The edit matches the journal's ISSN", "left", 6.8),
        "This external match earns no credit": ("The benchmark expects 22-Mar", "left", 6.8),
    }, output_name="fig_scoring_examples.pdf")
    relabel("fig_example_transfer.pdf", "0186d00d829837ecb22ccf4cd7a3cf97fdc0f7313aeb09cf002d9034507b8891", {
        "F: newer record": ("F: different record", "left", 7),
    }, output_name="fig_city_transfer.pdf")


if __name__ == "__main__":
    paper_labels()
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
