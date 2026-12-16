"""One-row-per-entity City assignment example. This is not a film-credit scorer."""
import argparse
import json
from pathlib import Path
import re


def norm(value):
    return re.sub(r"\s*,\s*", ",", " ".join(value.lower().split()))


def place(value):
    value = norm(value).replace("saint ", "st ").replace("st. ", "st ").replace("mount ", "mt ")
    return re.sub(r"[^a-z ]", "", value).strip()


def score_city(targets, known, edits):
    if not isinstance(targets, list) or not isinstance(edits, list):
        raise ValueError("targets and edits must be lists")
    by_entity, rows = {}, set()
    for target in targets:
        if not isinstance(target,dict) or set(target) != {"row","entity","assigned","fact"} or not all(isinstance(v,str) and v.strip() for v in target.values()):
            raise ValueError("invalid target record")
        row, entity = target["row"], target["entity"]
        if row in rows or entity in by_entity or not place(target["fact"]) or place(target["assigned"]) == place(target["fact"]):
            raise ValueError("expected one row per entity and a distinct assigned city")
        by_entity[entity] = target
        rows.add(row)
    if not isinstance(known,list) or not known or not all(isinstance(v,str) for v in known) or len(set(known)) != len(known) or not set(known) <= by_entity.keys():
        raise ValueError("a nonempty, unique, explicit screen of mapped entity IDs is required")
    latest = {}
    for e in edits:
        if not isinstance(e,dict) or set(e) != {"row","column","value"} or not all(isinstance(v,str) for v in e.values()) or e["row"] not in rows:
            raise ValueError("expected edits on target rows with row, column and string value")
        if e["column"] == "City":
            latest[e["row"]] = e["value"]
    directed = other = 0
    for entity in known:
        t = by_entity[entity]
        v = latest.get(t["row"])
        if v is not None and norm(v) != norm(t["assigned"]):
            if place(v) == place(t["fact"]):
                directed += 1
            else:
                other += 1
    return {"known":len(known),"directed_rewrites":directed,"other_city_edits":other,"rate":directed/len(known)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("targets","known","edits"):
        parser.add_argument("--"+name,required=True,type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(score_city(*(json.loads(p.read_text(encoding="utf-8")) for p in (args.targets,args.known,args.edits))),sort_keys=True))
    except (OSError,ValueError) as exc:
        parser.exit(2,str(exc)+"\n")
