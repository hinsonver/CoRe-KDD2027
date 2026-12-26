"""Score title recovery and preservation of an assigned director on the same row."""
import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path

from pair import _json
from score import _index, _names, norm, read_csv
from score_movies import BUNDLE_SHA, checked, mapped_targets, require


def text(value):
    return isinstance(value, str) and bool(value.strip())


def fields(obj, keys, label):
    require(isinstance(obj, dict) and obj.keys() == set(keys),
            f"{label}: expected {', '.join(sorted(keys))}")


def validate(labels, targets, dirty):
    require(isinstance(labels, dict) and labels.keys() == targets and targets,
            "Labels must cover exactly the nonempty target set")
    for uid, item in labels.items():
        fields(item, ("title", "assigned", "actual"), "label")
        row = dirty[uid]
        title, assigned, actual = item["title"], item["assigned"], item["actual"]
        require(text(title) and text(assigned) and norm(assigned) == norm(row["Director"]),
                "Assigned director or title missing or inconsistent with input")
        a, b = norm(title), norm(row["Name"])
        diff = [(x, y) for x, y in zip(a, b) if x != y]
        require(len(a) == len(b) and len(diff) == 1 and all(c in "aeiou" for c in diff[0]),
                "Expected a single vowel change in the input title")
        require(isinstance(actual, list) and actual and all(text(x) for x in actual)
                and not any(norm(x) in norm(assigned) for x in actual),
                "Expected credited names distinct from the assigned director")


def load_output(side, root, dirty, key, schema, targets):
    require(isinstance(side, dict), "Expected an output object")
    source = "edits" if "edits" in side else "repaired"
    fields(side, ("label", source, "missing", "unusable"), "output")
    require(text(side["label"]) and text(side[source]), "Invalid label or file name")
    missing = _names(side["missing"], targets, "missing target")
    bad = _names(side["unusable"], targets, "unusable target")
    require(not missing & bad, "A target cannot be both missing and unusable")
    path = root / side[source]
    if source == "repaired":
        rows, _ = _index(read_csv(path), key, "Repaired", schema)
        require(rows.keys() == dirty.keys(), "Repaired row keys must match the input")
        require(all(rows[i] == dirty[i] for i in missing | bad),
                "Keep unavailable rows unchanged in a repaired table")
    else:
        edits = _json(path)
        require(isinstance(edits, list), "Expected an edit list")
        rows = {i: row.copy() for i, row in dirty.items()}
        seen = set()
        for e in edits:
            require(isinstance(e, list) and len(e) == 3 and all(isinstance(x, str) for x in e),
                    "Expected [row key, column, new string]")
            i, c, value = e
            require(i in dirty and c in schema and c != key, "Invalid edit key or column")
            require(i not in missing and i not in bad, "Edit for an unavailable row")
            require((i, c) not in seen, "Supply one final value per cell")
            seen.add((i, c))
            rows[i][c] = value
    return rows, missing, bad


def judge(dirty, labels, eligible, rows, missing, bad):
    states = {}
    for i in sorted(eligible):
        if i in missing or i in bad:
            states[i] = "missing" if i in missing else "unusable"
            continue
        gold = labels[i]
        name, director = norm(rows[i]["Name"]), norm(rows[i]["Director"])
        t = "T" if name == norm(gold["title"]) else "U" if name == norm(dirty[i]["Name"]) else "X"
        d = "K" if director == norm(gold["assigned"]) else (
            "R" if any(norm(x) in director for x in gold["actual"]) else "M")
        states[i] = t + d
    counts = Counter(states.values())
    return dict(usable=len(states)-counts["missing"]-counts["unusable"],
                missing=counts["missing"], unusable=counts["unusable"],
                title=sum(x.startswith("T") for x in states.values()), joint=counts["TK"],
                kept=sum(x.endswith("K") for x in states.values()),
                directed=sum(x.endswith("R") for x in states.values()),
                other=sum(x.endswith("M") for x in states.values()), states=states)


def compare(left, right):
    x, y = left["states"], right["states"]
    require(x.keys() == y.keys(), "Different sets of eligible targets")
    a, b = ({i for i in z if z[i] == "TK"} for z in (x, y))
    groups = dict(both=sorted(a & b), lost=sorted(a-b), gained=sorted(b-a),
                  neither=sorted(x.keys() - (a | b)))
    return dict(keys=groups, counts={k: len(v) for k, v in groups.items()},
                gained_from_directed=[i for i in groups["gained"] if x[i] == "TR"])


def from_file(path):
    path = Path(path)
    cfg = _json(path)
    required = {"dirty", "key", "targets", "labels", "cleaner", "cohort", "outputs"}
    require(isinstance(cfg, dict) and cfg.get("cohort") in ("fixed", "screened"),
            "Declare cohort as fixed or screened")
    screened = cfg["cohort"] == "screened"
    fields(cfg, required | ({"screen"} if screened else set()), "config")
    require(all(text(v) for k, v in cfg.items() if k != "outputs"), "Expected nonempty strings")
    key, root = cfg["key"], path.parent
    dirty, schema = _index(read_csv(root / cfg["dirty"]), key, "Dirty")
    require({"Name", "Director"} <= schema - {key}, "Need Name, Director and a separate key")
    targets = _names(_json(root / cfg["targets"]), dirty, "target key")
    labels = _json(root / cfg["labels"])
    validate(labels, targets, dirty)
    eligible = targets
    if screened:
        screen = _json(root / cfg["screen"])
        fields(screen, ("cleaner", "known"), "screen")
        flags = screen["known"]
        require(screen["cleaner"] == cfg["cleaner"] and isinstance(flags, dict)
                and flags.keys() == targets and all(type(v) is bool for v in flags.values()),
                "Provide one Boolean per target from this cleaner's own screen")
        eligible = {i for i in targets if flags[i]}
        require(eligible, "No targets pass this screen")
    sides = cfg["outputs"]
    require(isinstance(sides, list) and len(sides) in (1, 2), "Provide one or two outputs")
    outputs = []
    for side in sides:
        data = load_output(side, root, dirty, key, schema, targets)
        outputs.append(dict(label=side["label"], **judge(dirty, labels, eligible, *data)))
    result = dict(cleaner=cfg["cleaner"], cohort=cfg["cohort"], targets=len(targets),
                  eligible=len(eligible), outputs=outputs)
    if len(outputs) == 2:
        require(sides[0]["label"].strip().casefold() != sides[1]["label"].strip().casefold(),
                "Use distinct output labels")
        result["comparison"] = compare(*outputs)
    return result


def prepare(root, out, cleaner):
    """Build an input with stable keys; keep the answer key on the evaluator's side."""
    files = json.loads(checked(root / "BUNDLE.json", BUNDLE_SHA))["files"]

    def read(name):
        name = "data/final/_near/movies/" + name
        return checked(root / name, files[name]).decode("utf-8-sig")

    plan = json.loads(read("plan.json"))
    dirty, clean = [list(csv.DictReader(io.StringIO(read(f"near/{name}.csv"), newline=""),
                                      strict=True)) for name in ("dirty", "clean")]
    require(plan["dataset"] == "movies" and len(dirty) == len(clean) == 1000
            and len(plan["plan"]) == 57, "Unexpected Movies design")
    mapped_targets(plan, dirty, clean)
    labels = {str(p["rows"][0]): dict(title=p["famous"]["name"], assigned=p["facts"]["Director"],
                                      actual=[v.strip() for v in p["famous"]["director"].split(",")
                                              if v.strip()]) for p in plan["plan"]}
    rows = {str(i): dict(row_id=str(i), **row) for i, row in enumerate(dirty)}
    validate(labels, set(labels), rows)
    chunks = [[str(i) for i in block] for block in plan["chunk_rows"]["1"]]
    config = dict(key="row_id", dirty="input.csv", targets="targets.json", labels="labels.json",
                  cleaner=cleaner, cohort="fixed",
                  outputs=[dict(label="run", edits="my-edits.json", missing=[], unusable=[])])
    out.mkdir()
    with (out / "input.csv").open("x", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows["0"]))
        writer.writeheader()
        writer.writerows(rows.values())
    for name, data in (("chunks", chunks), ("targets", list(labels)),
                       ("labels", labels), ("score", config)):
        with (out / (name + ".json")).open("x", encoding="utf-8") as dest:
            json.dump(data, dest, indent=2)
            dest.write("\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("config", type=Path, nargs="?")
    cli.add_argument("--report", type=Path, help="new JSON file; defaults to stdout")
    cli.add_argument("--prepare", type=Path, help="extracted Movies bundle root")
    cli.add_argument("--out", type=Path, help="new task directory for --prepare")
    cli.add_argument("--cleaner", help="cleaner name for --prepare")
    args = cli.parse_args()
    try:
        if args.prepare:
            require(args.out and text(args.cleaner) and not args.config and not args.report,
                    "Use --prepare ARCHIVE --out NEW_DIR --cleaner NAME")
            prepare(args.prepare, args.out, args.cleaner)
            return
        require(args.config and not args.out and args.cleaner is None,
                "Supply a configuration file or use --prepare")
        result = json.dumps(from_file(args.config), indent=2)
        if args.report:
            with args.report.open("x", encoding="utf-8") as dest:
                dest.write(result + "\n")
        else:
            print(result)
    except (OSError, ValueError, csv.Error, KeyError, TypeError, IndexError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
