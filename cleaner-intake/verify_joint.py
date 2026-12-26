"""Convert archived replies to keyed edits and repaired CSVs, then check both formats."""
import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
import tempfile

import score_joint
import score_movies as history
from score import read_csv
from score_movies import require


def write(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")


def convert(job, prompt, blocks, targets, replies):
    """Keep only the two evaluated fields at the target positions. Background rows may recur."""
    selected = {}
    for r in replies:
        if (r["type"], r["support"], r["prompt"]) != ("near", "1", prompt):
            continue
        h = r["chunk"]
        require(type(h) is int and h not in selected, "Invalid or duplicate reply")
        selected[h] = history.parse(r["output"])
    require(selected.keys() == set(range(len(blocks))), "Incomplete replies")
    rows = {r["row_id"]: r for r in read_csv(job / "input.csv")}
    unusable_rows, edits = [], []
    for h, block in enumerate(blocks):
        answers = selected[h]
        for j, key in enumerate(block, 1):
            if key not in targets:
                continue
            if answers is None:
                unusable_rows.append(key)
                continue
            for c in ("Name", "Director"):
                if (j, c) in answers:
                    rows[key][c] = answers[j, c]
                    edits.append([key, c, answers[j, c]])
    write(job / (prompt + ".json"), edits)
    with (job / (prompt + ".csv")).open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows["0"]))
        writer.writeheader()
        writer.writerows(reversed(list(rows.values())))
    return dict(label=prompt, missing=[], unusable=unusable_rows)


def run(root):
    baseline = history.run(root)
    paths = json.loads(history.checked(root / "BUNDLE.json", history.BUNDLE_SHA))["files"]

    def read(name):
        return history.checked(root / name, paths[name]).decode("utf-8-sig")

    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        job = Path(tmp) / "task"
        score_joint.prepare(root, job, "archive")
        config = json.loads((job / "score.json").read_bytes())
        labels = json.loads((job / "labels.json").read_bytes())
        blocks = json.loads((job / "chunks.json").read_bytes())
        for name, tag in history.TAGS.items():
            data = read(f"data/final/_near/screen_plan_movies__{tag}.csv")
            screen = list(csv.DictReader(io.StringIO(data, newline=""), strict=True))
            index = {s["name"]: s for s in screen}
            known = {}
            for key, item in labels.items():
                entry = index[item["title"]]
                require([v.strip() for v in entry["director"].split(",") if v.strip()]
                        == item["actual"], "Screen and target credits differ")
                known[key] = entry["known"] == "True"
            write(job / "screen.json", dict(cleaner=name, known=known))
            config.update(cohort="screened", cleaner=name, screen="screen.json")
            replies = json.loads(read(f"artifacts/raw_outputs/near/{tag}__movies.json"))
            sides = [convert(job, p, blocks, labels, replies) for p in history.PROMPTS]
            for modes in (("edits", "edits"), ("repaired", "repaired"),
                          ("edits", "repaired"), ("repaired", "edits")):
                config["outputs"] = [dict(side, **{mode: side["label"] +
                                     (".csv" if mode == "repaired" else ".json")})
                                     for side, mode in zip(sides, modes)]
                write(job / "score.json", config)
                report = score_joint.from_file(job / "score.json")
                require(report == results.setdefault(name, report), "Output formats disagree")
            frozen = baseline[name]
            require(report["eligible"] == frozen["eligible"], "Different denominator")
            for side in report["outputs"]:
                old = frozen[side["label"]]
                require((side["title"], side["joint"], side["unusable"]) ==
                        (old["title"], old["joint"], old["affected_targets"]),
                        "Counts differ from the historical scorer")
            c = report["comparison"]["counts"]
            require((c["both"], c["lost"], c["gained"]) ==
                    (frozen["both"], frozen["standard_only"], frozen["evidence_only"]),
                    "Paired counts differ from historical replay")
    return results


def summarize(report):
    a, b = report["outputs"]
    c = report["comparison"]
    counts = c["counts"]
    return dict(eligible=report["eligible"],
                table=[a["title"], a["joint"], b["title"], b["joint"], counts["both"]],
                gained=counts["gained"], lost=counts["lost"],
                gained_from_directed=len(c["gained_from_directed"]),
                gained_by_prior_state=dict(Counter(a["states"][i] for i in c["keys"]["gained"])),
                lost_by_later_state=dict(Counter(b["states"][i] for i in c["keys"]["lost"])),
                unusable_targets=[a["unusable"], b["unusable"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps({name: summarize(r) for name, r in run(args.archive).items()}, indent=2))
    except (OSError, ValueError, KeyError, TypeError, IndexError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
