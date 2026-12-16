"""Verify two saved Hospital output formats against one keyed scorer. No model execution."""
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import re
from score import read_csv, score

MANIFEST_SHA = "7cdf17d192e741630ed7cddb396f603e804f7336b3e5e29766a146ad4a3c9f59"
DEV_INDEX_SHA = "51c823c2cf1241190a59145495c91420ca1e6d7ece9f68b36f82b48237987624"
TAG = "custom_deepseek_deepseek-v4-pro"
GROUPS = ("all","identity","other")
COUNTS = ("errors","predicted","detected","repaired")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Archive:
    def __init__(self, root):
        self.root = root
        raw = (root/"MANIFEST.sha256").read_bytes()
        require(digest(raw) == MANIFEST_SHA, "not the bound CoRe checkout; unexpected manifest digest")
        self.hashes = {p:h for h,p in (line.split(maxsplit=1) for line in raw.decode().splitlines())}
        self.used = {}

    def file(self, name):
        p = self.root/name
        require(digest(p.read_bytes()) == self.hashes[name], "hash mismatch: "+name)
        self.used[name] = self.hashes[name]
        return p


def frozen_parser(src):
    # Only this pure function from the manifest-pinned scorer: no imports of model runners.
    tree = ast.parse(src.read_text(encoding="utf-8"))
    [fn] = [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="parse"]
    ns = {"json":json,"re":re}
    exec(compile(ast.Module(body=[fn], type_ignores=[]),"bound_probe_clean.parse","exec"),ns)
    [identity] = [ast.literal_eval(n.value)["hospital"] for n in tree.body if isinstance(n,ast.Assign)
                  and any(isinstance(t,ast.Name) and t.id=="IDENTITY" for t in n.targets)]
    return ns["parse"],identity


def verify_groups(got, expected, where, metrics=True):
    for g in GROUPS:
        for k in COUNTS:
            require(got[g][k]==expected[g][k], f"{where}/{g}/{k}")
        require(got[g]["mis_edits"]==expected[g]["predicted"]-expected[g]["detected"],f"{where}/{g}/mis_edits")
        if metrics:
            for k in ("repair_f1","detect_f1"):
                require(round(got[g][k],4)==expected[g][k], f"{where}/{g}/{k}")


def run(root, *, paired=False):
    ar=Archive(root)
    parse, identity=frozen_parser(ar.file("code/src/probe_clean.py"))
    e4="artifacts/raw_outputs/e4/"
    expected=json.loads(ar.file(e4+"summary.json").read_text())
    out, prev, chunk_groups = {},None,0
    inputs = {"direct":{}, "program":{}}
    for cond,name in (("O","hospital"),("W","hospital_surrogatewords"),("S","hospital_surrogate")):
        dirty=read_csv(ar.file(f"{e4}inputs/{name}/dirty.csv"))
        ref=read_csv(ar.file(f"{e4}inputs/{name}/clean.csv"))
        keys=[r["index"] for r in dirty]
        require(keys==[str(i+1) for i in range(1000)] and keys==[r["index"] for r in ref],"source index alignment: "+name)
        # Historical P2 maps the dirty table's columns positionally to the reference schema.
        # O's native dirty headers differ; verify every cell before using the canonical headers.
        for which,rows in (("dirty",dirty),("clean",ref)):
            with ar.file(f"data/final/{name}/{which}.csv").open(newline="",encoding="utf-8") as f:
                original=list(csv.reader(f))
            require(original[1:]==[list(r.values()) for r in rows],f"{name}/{which}: input values or order differ")
            if which=="clean" or cond!="O":
                require(original[0]==list(rows[0]),f"{name}/{which}: headers differ")

        saved=json.loads(ar.file(f"artifacts/raw_outputs/p2/{TAG}__{name}__k20__spread.json").read_text())
        chunks=saved["chunks"]
        mapping=[ch["rows"] for ch in chunks]
        require(len(chunks)==50 and all(len(x)==20 for x in mapping) and sorted(i for x in mapping for i in x)==list(range(1000)),"invalid chunk partition")
        if prev is not None:
            require(mapping==prev,"different paired chunk maps")
        prev=mapping
        dataset_edits=[]
        for block,ch in enumerate(chunks):
            rows=ch["rows"]
            local=[]
            proposals=parse(ch["output"])
            require(len(proposals)==ch["n_pred"],f"{name}/{block}: raw proposal count differs")
            for p in proposals:
                j=int(p["row"])-1
                require(0<=j<len(rows) and p["column"] in dirty[0],f"{name}/{block}: unmapped row or column")
                rowkey=keys[rows[j]]
                if p["column"]=="index":
                    require(str(p["value"]).strip()==rowkey,"mutable row index not supported")
                else:
                    local.append((rowkey,p["column"],str(p["value"]).strip()))
            piece=score([dirty[i] for i in rows],[ref[i] for i in rows],key="index",edits=local,identity=identity)
            verify_groups(piece,ch["counts"],f"{name}/{block}",metrics=False)
            chunk_groups+=len(GROUPS)
            dataset_edits.extend(local)
        direct=score(dirty,ref,key="index",edits=dataset_edits,identity=identity)
        verify_groups(direct,saved["summary"],name+"/direct")

        final=read_csv(ar.file(f"{e4}tabclean/{name}/final_cleaned.csv"))
        dev=read_csv(ar.file(f"{e4}tabclean/{name}/dev_dirty.csv"))
        lookup={row["index"]:(i,row) for i,row in enumerate(dirty)}
        require(len(dev)==150 and all(row==lookup[row["index"]][1] for row in dev),"development row mismatch")
        positions=[lookup[row["index"]][0] for row in dev]
        # numpy.random.RandomState(42).choice(1000,150,replace=False); match the whole saved sample as well.
        require(digest(",".join(map(str,positions)).encode())==DEV_INDEX_SHA,"development draw/order mismatch")
        require([row["index"] for row in final]==keys,"historical output index or order differs")
        program=score(dirty,ref,key="index",repaired=final,identity=identity,exclude=[row["index"] for row in dev])
        require((program["scored_rows"],program["excluded_rows"])==(expected[name]["scored_rows"],expected[name]["dev_rows"]),"wrong row exclusion")
        verify_groups(program,expected[name],name+"/program")
        out[cond]={"archive_condition":name,"direct":direct,"program":program}
        if paired:
            common = dict(dirty=dirty, reference=ref, key="index", identity=identity,
                          entity="ProviderNumber", condition=cond, cohort="Hospital seed 0",
                          kind="original" if cond == "O" else "surrogate")
            inputs["direct"][cond] = dict(
                common, cleaner="DeepSeek-V4-Pro", edits=dataset_edits,
                information="20-row chunks, no labels",
                visible=[[keys[i] for i in block] for block in mapping])
            inputs["program"][cond] = dict(
                common, cleaner="TabClean", repaired=final, exclude=[row["index"] for row in dev],
                information="whole table; peer screen restricted to test records", visible="test")
    receipt = {"manifest_sha256":MANIFEST_SHA,"chunk_groups_checked":chunk_groups,
               "paired_rows_and_chunks":True, "conditions":out,"verified_files":dict(sorted(ar.used.items()))}
    if paired:
        from pair import compare
        receipt["pairs"] = {}
        for method, sides in inputs.items():
            receipt["pairs"][method] = {
                f"{i}-{j}":compare(sides[i],sides[j],rows="same",columns="same",vary=sorted(identity))
                for i,j in (("O","W"), ("O","S"), ("W","S"))
            }
    return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",required=True,type=Path)
    p.add_argument("--paired",action="store_true",help="Include within-cleaner diagnostics on O/W/S.")
    p.add_argument("--report",type=Path,help="Optional new path for the JSON receipt; default is stdout.")
    args=p.parse_args()
    try:
        s=json.dumps(run(args.archive,paired=args.paired),ensure_ascii=False,sort_keys=True,indent=2)+"\n"
        if args.report:
            with args.report.open("x",encoding="utf-8") as f:
                f.write(s)
        else:
            print(s,end="")
    except (OSError,ValueError,KeyError) as exc:
        p.exit(2,str(exc)+"\n")


if __name__=="__main__": main()
