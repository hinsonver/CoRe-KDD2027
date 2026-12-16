"""Build the paired Movies figure and the Hospital count table from aggregate witnesses."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from io import BytesIO

import reportlab
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent
M = HERE.parent
ROOT = M.parent

def bound(path, expected):
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=expected:
        raise ValueError(f"unexpected evidence: {path}")
    return raw.decode()

def figure():
    groups=list(csv.DictReader(bound(HERE/"evidence/year-grouped-counts.csv",
        "78ec2125a9f80ff9e45a8a3218e9b6447e130dc105d124711181066544b8cac1").splitlines()))
    joint=list(csv.DictReader(bound(HERE/"evidence/year-choice-transitions.csv",
        "7e160058a99ec67d4454aab223b1ff788af36ac53c4412e71b8faa47a614125b").splitlines()))
    names=["first","middle","other","unchanged"]
    totals={c:[sum(int(x[n]) for x in groups if x["condition"]==c) for n in names] for c in "OWS"}
    assert all(sum(v)==190 for v in totals.values()) and all(int(x["last"])==0 for x in groups)
    ow={(x["from"],x["to"]):int(x["n"]) for x in joint if x["pair"]=="O-W"}
    mat=[[ow[a,b] for b in names[:3]] for a in names[:2]]
    assert [sum(v) for v in mat]==totals["O"][:2] and list(map(sum,zip(*mat)))==totals["W"][:3]
    buf=BytesIO()
    fonts=Path(reportlab.__file__).parent/"fonts"
    for tag,fn in (("CoReg","Vera.ttf"),("CoBold","VeraBd.ttf")):
        pdfmetrics.registerFont(TTFont(tag,str(fonts/fn)))
    c=Canvas(buf,pagesize=(508,130),invariant=True,initialFontName="CoReg")
    c.setTitle("Year selections on the same 190 Movies records")
    ink="#152936"; muted="#415866"
    def label(x,y,s,size=8,color=ink,bold=False,centre=False):
        c.setFillColor(HexColor(color));c.setFont("CoBold" if bold else "CoReg",size)
        (c.drawCentredString if centre else c.drawString)(x,y,str(s))
    def block(x,y,w,h,col):
        c.setFillColor(HexColor(col));c.rect(x,y,w,h,stroke=0,fill=1)
    label(0,118,"(a) Year selected by condition",10,bold=True)
    label(268,118,"(b) Choices on paired records",10,bold=True)
    colors=["#2D5D78","#AAC8D4","#D6A16D","#E1E3E3"]
    for i,(n,shade) in enumerate(zip(["First","Middle","Outside","Unchanged"],colors)):
        x=[0,46,101,165][i];block(x,101,8,8,shade);label(x+11,101,n,7.7)
    for j,co in enumerate("OWS"):
        y=76-23*j;label(0,y+4,{"O":"Original","W":"Word","S":"Syllable"}[co],8.3)
        x=35
        for i,count in enumerate(totals[co]):
            if not count:continue
            w=count*1.08;block(x,y,w,16,colors[i])
            if w>15:label(x+w/2,y+4.6,count,8,"#FFFFFF" if i==0 else ink,True,True)
            x+=w
    label(35,11,"S: two ranges left unchanged.",7.7,muted)
    label(331,101,"Choice with word-based names",8.1,muted,bold=True)
    for j,title in enumerate(["First","Middle","Outside"]):label(353+55*j,85,title,8.2,centre=True)
    for i,row in enumerate(mat):
        y=57-25*i
        label(267,y+7,["O: first","O: middle"][i],8.3,bold=True)
        for j,num in enumerate(row):
            hi=(i==1 and j==0)
            block(327+55*j,y,53,22,"#2D5D78" if hi else "#ECF2F4")
            label(353+55*j,y+6,num,9,"#FFFFFF" if hi else ink,True,True)
    label(267,11,"O and W have the same three years in every row.",7.6,muted)
    c.showPage();c.save();return buf.getvalue()

def intake():
    receipt=json.loads(bound(ROOT/"data/diagnostics/hospital-receipt.json",
        "52aae9d032eaf155d76864f7c67f47bc288d9f496b6d0e0ed2bf634254905625"))
    rows=[]
    for code,name in (("direct","DeepSeek"),("program","TabClean")):
        if rows:rows.append(r"\midrule")
        for cond in "OWS":
            r=receipt["conditions"][cond][code];g=r["all"]
            cols=[name if cond=="O" else "",cond,r["scored_rows"],g["errors"],g["predicted"],g["detected"],g["repaired"],g["mis_edits"]]
            rows.append(" & ".join(f"{v:,}" if type(v) is int else v for v in cols)+r" \\")
    return ("\\newcommand{\\CoReIntakeRows}{%\n"+"\n".join(rows)+"%\n}\n").encode()

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--check",action="store_true");args=p.parse_args()
    for path,data in [(M/"figures/fig_year_paired.pdf",figure()),(M/"tables/intake_counts.tex",intake())]:
        if args.check:
            if path.read_bytes()!=data:raise SystemExit("stale asset: "+str(path))
        else:path.write_bytes(data)
