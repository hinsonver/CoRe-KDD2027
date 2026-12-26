"""Re-score fixed Hospital outputs with and without one provider's county cells."""
import argparse
from collections import Counter
import json
from pathlib import Path

from score import read_csv, norm, prepare, metrics
from verify_hospital import (Archive, DEV_INDEX_SHA, TAG, digest, frozen_parser,
                             require, verify_groups)

MODELS = {
    "custom_deepseek_deepseek-v4-pro": "DeepSeek-V4-Pro",
    "custom_qwen_qwen3.8-max": "Qwen3.8-Max",
    "custom_z-ai_glm-5.3": "GLM-5.3",
    "openai_gpt-6.1-sol": "GPT-6.1-Sol",
    "local_qwen2.5-7b": "Qwen2.5-7B",
    "local_llama3.1-8b": "Llama-3.1-8B",
    "local_qwen2.5-14b": "Qwen2.5-14B",
    "local_qwen2.5-32b-awq": "Qwen2.5-32B"
}
RAW = "artifacts/raw_outputs/"
COUNTY = "CountyName"
COLUMNS = ("errors", "predicted", "detected", "repaired")


def scores(counts):
    den = counts["errors"] + counts["predicted"]
    require(den > 0, "empty F1 denominator")
    return dict(counts, repair_f1=2*counts["repaired"]/den,
                detect_f1=2*counts["detected"]/den)


def without_county(obj, target, original):
    # Count states only for the cells on scored rows. All other fields stay in.
    states = Counter(obj.state(k, COUNTY) for k in target if k not in obj.skip)
    removed = dict(errors=states["U"] + states["X"] + states["R"],
                   predicted=states["M"] + states["X"] + states["R"],
                   detected=states["X"] + states["R"], repaired=states["R"])
    result = dict(omitted_states=dict(sorted(states.items())), omitted_counts=removed)
    for group in ("all", "identity"):
        full = {k:original[group][k] for k in COLUMNS}
        result[group] = dict(full=scores(full),
                             excluded=scores({k:full[k]-removed[k] for k in COLUMNS}))
    return result

def direct(ar, name, tag, parse, common, target):
    saved = json.loads(ar.file(f"{RAW}p2/{tag}__{name}__k20__spread.json").read_bytes())
    blocks = saved["chunks"]
    mapping = [b["rows"] for b in blocks]
    require(len(blocks)==50 and all(len(v)==20 for v in mapping)
            and sorted(i for v in mapping for i in v)==list(range(1000)), "chunk map")
    edits = []
    for b in blocks:
        candidates = parse(b["output"])
        require(len(candidates) == b["n_pred"], "proposal count differs")
        for p in candidates:
            try:
                j = int(p["row"])-1
            except (TypeError, ValueError):
                continue
            col = str(p["column"])
            if not 0 <= j < len(b["rows"]) or col not in common["reference"][0]:
                continue
            uid = str(b["rows"][j]+1)
            value = str(p["value"]).strip()
            edits.append((uid, col, value))
    # Historical direct scoring counts proposals on the index column as well.
    # Match by the immutable input position, keeping index as ordinary data.
    data = {side:[dict(row, _source_key=row["index"]) for row in common[side]]
            for side in ("dirty", "reference")}
    obj = prepare(**data, key="_source_key", identity=common["identity"], edits=edits)
    full = metrics(obj)
    verify_groups(full, saved["summary"], name + "/" + tag, metrics=False)
    record = without_county(obj, target, full)
    record["colbert_edits"] = sum(obj.pred.get((uid, COUNTY))=="colbert" for uid in target)
    return record, mapping


def aligned(ar, name, common, target, mapping):
    """As in aligned.score, only evaluate proposed fixes at listed errors."""
    root = RAW + "aligned/"
    labels = json.loads(ar.file(root+"labels_hospital.json").read_bytes())["hospital"]
    expected = json.loads(ar.file(root+f"compare__hospital__{TAG}.json").read_bytes())
    require(len(set(labels))==len(labels)==20, "expected twenty distinct examples")
    rows = [[i for i in block if i not in labels] for block in mapping]
    dirty, gold = common["dirty"], common["reference"]
    records = {}
    for run in range(4):
        f = f"baran__{name}__run{run}.json" if run<3 else f"{TAG}__{name}.json"
        blocks = json.loads(ar.file(root+f).read_bytes())
        require([b["rows"] for b in blocks]==rows, "aligned test rows")
        edits = []
        for block in blocks:
            fixes = {(i,col):v for i,col,v in block["fixes"]}
            for (i,col),v in fixes.items():
                require(i in block["rows"], "off-block correction")
                if col in gold[i] and dirty[i][col]!=gold[i][col] and v is not None:
                    edits.append((str(i+1),col,str(v)))
        obj = prepare(**common, exclude=[str(i+1) for i in labels], edits=edits)
        full = metrics(obj)
        for group in ("identity","all","other"):
            check = expected[name+"|"+group]
            dest = check["baran_runs"][run] if run<3 else check["llm"]
            # Historical aligned.compare rounded the four-decimal f1_of result again.
            # Use this convention only to check the archived display, never to compute deltas.
            require(round(round(full[group]["repair_f1"],4),3)==dest, f+"/"+group)
        key = f"Baran-{run}" if run<3 else MODELS[TAG]
        records[key] = without_county(obj, target, full)
    return records

def program(ar, name, common, target):
    prefix = f"{RAW}e4/tabclean/{name}/"
    dev = read_csv(ar.file(prefix+"dev_dirty.csv"))
    final = read_csv(ar.file(prefix+"final_cleaned.csv"))
    skip = [r["index"] for r in dev]
    require(digest(",".join(str(int(k)-1) for k in skip).encode())==DEV_INDEX_SHA,
            "development set mismatch")
    require(all(r==common["dirty"][int(r["index"])-1] for r in dev), "development values")
    obj = prepare(**common, repaired=final, exclude=skip)
    full = metrics(obj)
    verify_groups(full, json.loads(ar.file(RAW+"e4/summary.json").read_bytes())[name], name)
    repaired = {(uid,c) for uid,c in obj.pred if uid not in obj.skip and obj.state(uid,c)=="R"}
    return without_county(obj, target, full), repaired


def run(root):
    ar = Archive(root)
    parse, identity = frozen_parser(ar.file("code/src/probe_clean.py"))
    require(COUNTY in identity, "county missing from identity columns")
    output = {"direct":{}, "tabclean":{}, "aligned":{}}
    table_names = {"O":"hospital"}
    for seed in range(3):
        for key, name in (("W","hospital_surrogatewords"),("S","hospital_surrogate")):
            table_names[key+str(seed)] = name + (f"_s{seed}" if seed else "")
    repaired = {}
    mapping = None
    for cond, name in table_names.items():
        ref, dirty = [read_csv(ar.file(f"data/final/{name}/{side}.csv")) for side in ("clean","dirty")]
        if cond=="O":
            # The native dirty headers in Hospital O differ. The archive uses column order.
            require(len(dirty[0])==len(ref[0]), "original schema mismatch")
            dirty = [dict(zip(ref[0],r.values())) for r in dirty]
            target = {r["index"] for r in ref if r["ProviderNumber"]=="10019"}
            require(len(target)==25 and all(r[COUNTY]=="jefferson" for r in ref
                                            if r["index"] in target), "provider reference")
            errors = {(d["index"],c) for d,g in zip(dirty,ref) for c in g if g[c]!=d[c]}
            omitted = {(uid,COUNTY) for uid in target}
            require(len(omitted & errors)==3, "county error count")
        keys = [str(i+1) for i in range(1000)]
        require(all([r["index"] for r in rows]==keys for rows in (ref,dirty)), "row order")
        require(errors=={(d["index"],c) for d,g in zip(dirty,ref) for c in g if g[c]!=d[c]},
                "unpaired error mask")
        common = dict(dirty=dirty, reference=ref, identity=identity, key="index")
        output["direct"][cond] = {}
        for tag, label in MODELS.items():
            record, blocks = direct(ar, name, tag, parse, common, target)
            if mapping is None:
                mapping = blocks
            require(blocks==mapping, "paired block mismatch")
            output["direct"][cond][label] = record
        if cond in ("O","W0","S0"):
            output["tabclean"][cond], repaired[cond] = program(ar, name, common, target)
            output["aligned"][cond] = aligned(ar, name, common, target, mapping)
    output["tabclean_O_W"] = {}
    for label, mask in (("full",set()),("excluded",omitted)):
        o, w = repaired["O"]-mask, repaired["W0"]-mask
        output["tabclean_O_W"][label] = dict(both=len(o&w),lost=len(o-w),gained=len(w-o))
    output["source_sha256"] = ar.used
    return output


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",required=True,type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive), indent=2))
