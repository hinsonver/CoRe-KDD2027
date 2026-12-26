#!/usr/bin/env python3
"""Compare two saved outputs of one cleaner on aligned versions of the same records."""
import argparse
import json
from pathlib import Path

from evidence import Evidence, paired_peers
from score import metrics, prepare, read_csv

DATA = {"key", "dirty", "reference", "edits", "repaired", "identity", "exclude"}
META = {"condition", "kind", "cleaner", "cohort", "information"}
OPTIONAL = {"visible", "entity", "candidates", "diagnostics"}


def _prepare(side):
    if not isinstance(side, dict) or not META.union({"dirty","reference","key"}) <= side.keys():
        raise ValueError("Each side needs condition, kind, cleaner, cohort, information, key, dirty and reference")
    unknown = side.keys() - DATA - META - OPTIONAL
    if unknown:
        raise ValueError("Unknown condition option: " + str(unknown))
    if any(not isinstance(side[x], str) or not side[x].strip() for x in META):
        raise ValueError("Condition metadata must be nonempty strings")
    fresh = side["condition"].strip().lower() in ("fresh", "f", "f0", "f1", "f2")
    if side["kind"] not in ("original", "surrogate") or fresh:
        raise ValueError("Only original and paired surrogate records can be compared")
    if len(side.keys() & {"repaired", "edits"}) != 1:
        raise ValueError("Each condition needs one output")
    return prepare(**{k:side[k] for k in DATA & side.keys()})


def _map(spec, left, right, name):
    if spec == "same":
        spec = {k:k for k in left}
    if (not isinstance(spec, dict) or set(spec) != set(left)
            or not all(isinstance(v, str) for v in spec.values())
            or len(spec) != len(right) or set(spec.values()) != set(right)):
        raise ValueError(f"{name} must map all keys one-to-one, including excluded rows")
    return spec


def _counts():
    def matrix(alphabet):
        return {x+y:0 for x in alphabet for y in alphabet}
    return dict(errors=0, valid=0, both_repaired=0, lost=0, gained=0,
                errors_by_transition=matrix("UXR"), valid_by_transition=matrix("KM"))


def _count(target, x, y):
    if x in "UXR":
        target["errors"] += 1
        target["errors_by_transition"][x+y] += 1
        target["both_repaired"] += x == y == "R"
        target["lost"] += x == "R" and y != "R"
        target["gained"] += x != "R" and y == "R"
    else:
        target["valid"] += 1
        target["valid_by_transition"][x+y] += 1


def _result(side, data, omitted):
    return {**{k:side[k] for k in sorted(META)}, "key":side["key"], "scores":metrics(data, omitted)}


def compare(left, right, *, rows, columns, vary):
    """Inputs are in memory. 'same' or complete maps align keys, never row offsets."""
    a, b = _prepare(left), _prepare(right)
    for k in ("cleaner", "cohort", "information"):
        if left[k] != right[k]:
            raise ValueError(f"Different {k} declarations")
    if left["condition"].strip().casefold() == right["condition"].strip().casefold():
        raise ValueError("Give conditions distinct names")
    rowmap = _map(rows, a.dirty, b.dirty, "rows")
    colmap = _map(columns, a.columns, b.columns, "columns")
    if not isinstance(vary, list) or not all(isinstance(c,str) and c in a.columns for c in vary) or len(set(vary)) != len(vary):
        raise ValueError("vary must list unique left data columns")
    if {rowmap[i] for i in a.skip} != b.skip or len(a.skip) == len(rowmap):
        raise ValueError("Different or empty evaluation populations")
    if {colmap[c] for c in a.identity} != b.identity:
        raise ValueError("Different identity fields")

    if ("diagnostics" in left) != ("diagnostics" in right):
        raise ValueError("Specify diagnostics for both sides")
    if "diagnostics" not in left:
        peers = paired_peers(left, right, a, b, rowmap, colmap)
        return _compare(left, right, a, b, rowmap, colmap, vary, peers)

    from views import View
    x = View(a, left["key"], left["diagnostics"], left)
    y = View(b, right["key"], right["diagnostics"], right)
    if {(rowmap[i], colmap[c]) for i,c in x.mask} != y.mask:
        raise ValueError("Cell masks do not correspond under the supplied maps")
    peers = paired_peers(x.inputs, y.inputs, a, b, rowmap, colmap)
    result = _compare(left, right, a, b, rowmap, colmap, vary, peers, (x,y))
    if x.mask:
        result["filtered"] = _compare(left, right, a, b, rowmap, colmap, vary,
                                      peers, (x,y), x.active, y.active)
    return result


def _compare(left, right, a, b, rowmap, colmap, vary, peers, views=None,
             omit_a=frozenset(), omit_b=frozenset()):
    fields = {c:_counts() for c in sorted(a.columns)}
    out = dict(left=_result(left,a,omit_a), right=_result(right,b,omit_b), vary=vary, cells=[], fields=fields,
               all=_counts(), identity=_counts(), other=_counts())
    pa, pb = peers
    if views is None:
        ea, eb = Evidence(left,a,pa,out["left"]), Evidence(right,b,pb,out["right"])
    else:
        ea, eb = views
        ea.start(omit_a, pa, out["left"], paired=True)
        eb.start(omit_b, pb, out["right"], paired=True)
    for i in sorted(rowmap):
        j = rowmap[i]
        for c in fields:
            d = colmap[c]
            x, y = a.state(i,c), b.state(j,d)
            if (x in "UXR") != (y in "UXR"):
                raise ValueError(f"Different error locations at {i!r}, {c!r}")
            changed = (a.dirty[i][c] != b.dirty[j][d] or a.gold[i][c] != b.gold[j][d])
            if changed and c not in vary:
                raise ValueError(f"Changed invariant input at {i!r}, {c!r}")
            if i in a.skip or (i,c) in omit_a:
                continue
            group = "identity" if c in a.identity else "other"
            for counts in (out["all"], out[group], fields[c]):
                _count(counts,x,y)
            if x == y == "K":
                continue
            cell = dict(left=dict(key=i,column=c,state=x), right=dict(key=j,column=d,state=y),
                        input_changed=changed, group=group)
            if views is None:
                first, second = ea.annotate(cell["left"]), eb.annotate(cell["right"])
            else:
                first = ea.annotate(cell["left"], (x,y))
                second = eb.annotate(cell["right"], (x,y))
            if first and second:
                cell["same_candidates"] = first == second
            out["cells"].append(cell)
    return out


def _distinct(entries):
    obj = {}
    for key, value in entries:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_distinct)


def from_file(path):
    path = Path(path)
    config = _json(path)
    if not isinstance(config, dict) or config.keys() != {"left","right","rows","columns","vary"}:
        raise ValueError("Expected left, right, rows, columns and vary")
    for k in ("left","right"):
        side = config[k]
        if not isinstance(side,dict):
            raise ValueError(f"{k} must be a JSON object")
        for field in side.keys() & {"dirty","reference","repaired","edits"}:
            if not isinstance(side[field],str):
                raise ValueError(f"{field} must be a file path")
            source = path.parent/side[field]
            side[field] = _json(source) if field == "edits" else read_csv(source)
    return compare(**config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="pair JSON; paths are relative to this file")
    parser.add_argument("--report", type=Path, help="new JSON file (default: stdout)")
    args = parser.parse_args()
    try:
        result = json.dumps(from_file(args.config), ensure_ascii=False, indent=2)
        if args.report:
            with args.report.open("x", encoding="utf-8") as f:
                f.write(result + "\n")
        else:
            print(result)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
