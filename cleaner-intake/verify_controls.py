"""Reproduce paired construction checks and the descriptive results in Report §6.4."""
import argparse
import json
from pathlib import Path
import re
from statistics import mean

from score import norm, read_csv
from score_movies import BUNDLE_SHA, checked
from verify_hospital import Archive, TAG, frozen_parser, require

RAW = "artifacts/raw_outputs/"
PROVIDER = "ProviderNumber"
VARIANTS = {"O": "", "W": "_surrogatewords", "S": "_surrogate"}


def tables(ar, name):
    d, g = (read_csv(ar.file(f"data/final/{name}/{side}.csv")) for side in ("dirty", "clean"))
    require(len(d) == len(g) == 1000, "unexpected table length")
    if name == "hospital":
        # The original Hospital tables use different headers in the same order.
        require(len(d[0]) == len(g[0]), "different column counts")
        d = [dict(zip(g[0], row.values())) for row in d]
    require(list(d[0]) == list(g[0]), "different schemas")
    key = "index" if name.startswith("hospital") else "id"
    require(all(x[key] == y[key] for x, y in zip(d, g)), "unpaired rows")
    return d, g


def hospital(ar):
    parse, identity = frozen_parser(ar.file("code/src/probe_clean.py"))
    prefix = RAW + "aligned/"
    labels = json.loads(ar.file(prefix + "labels_hospital.json").read_bytes())["hospital"]
    test = set(range(1000)) - set(labels)
    require(len(labels) == 20 and len(test) == 980, "invalid labeled rows")
    details = {}
    original = None
    for c, suffix in VARIANTS.items():
        name = "hospital" + suffix
        d, g = tables(ar, name)
        providers = {g[j][PROVIDER] for j in labels}
        errors = {(i, k) for i in test for k in identity if d[i][k] != g[i][k]}
        numbers = {(i, k) for i, k in errors if k == PROVIDER}
        remaining = errors - numbers
        require(all(d[i][PROVIDER] == g[i][PROVIDER] for i, k in remaining),
                "damaged provider key on a non-key error")
        # Group by provider membership before inspecting any predictions.
        same = {(i, k) for i, k in remaining if d[i][PROVIDER] in providers}
        require(all(any(g[j][PROVIDER] == d[i][PROVIDER] and norm(g[j][k]) == norm(g[i][k])
                        for j in labels) for i, k in same), "example lacks reference value")
        cities = {i for i in range(1000) if d[i]["City"] != g[i]["City"]}
        blocks = json.loads(ar.file(prefix + TAG + "__" + name + ".json").read_bytes())
        mapping = [block["rows"] for block in blocks]
        require(len(blocks) == 50 and sorted(i for b in mapping for i in b) == sorted(test),
                "invalid test partition")
        signature = (mapping, errors, same, cities)
        if original is None:
            original = signature
        require(original == signature, "test rows, errors or provider groups changed")
        edits = {}
        for block in blocks:
            fixes = []
            for p in parse(block["output"]):
                pos = int(p["row"]) - 1
                require(0 <= pos < len(block["rows"]), "invalid reply row")
                i, k, value = block["rows"][pos], p["column"], str(p["value"]).strip()
                fixes.append([i, k, value])
                if (i, k) in errors:
                    edits[i, k] = norm(value)
            require(fixes == block["fixes"], "reply and recorded edits disagree")
        acted = {(i, k) for (i, k), value in edits.items() if value != norm(d[i][k])}
        repaired = {(i, k) for i, k in acted if edits[i, k] == norm(g[i][k])}
        groups = {"same_provider": same, "other_providers": remaining - same,
                  "provider_number": numbers}
        record = {k: [len(v & repaired), len(v)] for k, v in groups.items()}
        record["edits"] = len(acted)
        record["city_elsewhere"] = sum(any(
            j != i and row[PROVIDER] == d[i][PROVIDER] and norm(row["City"]) == norm(g[i]["City"])
            for j, row in enumerate(d)) for i in cities)
        def words(value):
            return " " + " ".join(re.findall(r"[^\W_]+", value.casefold())) + " "
        record["city_in_name"] = sum(words(g[i]["City"]) in words(d[i]["HospitalName"]) for i in cities)
        record["city_errors"] = len(cities)
        details[c] = record
    return details


def replay(root, movies=None):
    ar = Archive(root)
    result = {"aligned": hospital(ar), "beers_city_state": {}, "raha_baran": {}}
    cases = None
    for c, suffix in VARIANTS.items():
        d, g = tables(ar, "beers" + (suffix or "_orig"))
        bad = {r["id"] for r, ref in zip(d, g) if r["city"] != ref["city"]}
        if cases is None:
            cases = bad
        require(bad == cases and len({r["id"] for r in d}) == len(d), "unpaired Beers cases")
        result["beers_city_state"][c] = sum(
            r["id"] in bad and not r["state"] and r["city"] == ref["city"] + " " + ref["state"]
            for r, ref in zip(d, g))
    sources = ["hospital", "beers"]
    if movies is not None:
        hashes = json.loads(checked(movies / "BUNDLE.json", BUNDLE_SHA))["files"]
        sources.append("movies")
    for ds in sources:
        scores = result["raha_baran"][ds] = {}
        for c, suffix in VARIANTS.items():
            tag = "beers_orig" if (ds, c) == ("beers", "O") else ds + suffix
            counts = []
            for seed in range(3):
                path = RAW + f"e5/{tag}__raha__seed{seed}.json"
                data = checked(movies / path, hashes[path]) if ds == "movies" else ar.file(path).read_bytes()
                run = json.loads(data)
                require((run["dataset"], run["mode"], run["seed"]) == (tag, "raha", seed),
                        "unexpected whole-table run")
                t = run["counts"]["identity"]
                counts.append([t[k] for k in ("errors", "predicted", "repaired", "detected")])
            f1 = [2 * r / (e + p) for e, p, r, _ in counts]
            scores[c] = dict(counts=counts, f1=f1, mean_f1=mean(f1))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="CoRe-Benchmark checkout at e6534139")
    parser.add_argument("--movies", type=Path, help="optional directory containing the Movies BUNDLE.json")
    args = parser.parse_args()
    try:
        print(json.dumps(replay(args.archive, args.movies), indent=2))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
