"""Paired prompt comparisons for the same retained films. Group numbers start at 1."""
from collections import Counter
from fractions import Fraction
from itertools import combinations

import verify_joint
from score_movies import require

PROMPTS = ("standard", "evidence")


def measure(states):
    n = len(states)
    counts = Counter(states)
    usable = n - counts["unusable"] - counts["missing"]
    title = sum(v.startswith("T") for v in states)
    kept = sum(v.endswith("K") for v in states)
    joint = counts["TK"]
    edits = title + sum(v.startswith("X") for v in states) + usable - kept
    bounds = [max(0, title + kept - usable), min(title, kept)]
    require(bounds[0] <= joint <= bounds[1], "Inconsistent marginal counts")
    return dict(eligible=n, usable=usable, title=title, kept=kept, joint=joint, edits=edits,
                bounds=bounds, f1_terms=[2 * title, n + edits], repair_f1=2 * title / (n + edits))


def compare(pairs):
    x, y = [measure(side) for side in zip(*pairs)]
    delta = Fraction(*y["f1_terms"]) - Fraction(*x["f1_terms"])
    return dict(standard=x, evidence=y, title=y["title"]-x["title"], joint=y["joint"]-x["joint"],
                net_bounds=[y["bounds"][j]-x["bounds"][1-j] for j in (0, 1)],
                f1_sign=(delta > 0)-(delta < 0), f1_difference=float(delta))


def sign(x):
    return (x > 0) - (x < 0)


def signs(xs):
    freq = Counter(sign(x) for x in xs)
    return [freq[-1], freq[0], freq[1]]


def summary(cases):
    def span(values):
        values = list(values)
        return [min(values), max(values)]

    return dict(subsets=len(cases), title_signs=signs(x["title"] for x in cases),
                joint_signs=signs(x["joint"] for x in cases),
                f1_signs=signs(x["f1_sign"] for x in cases),
                joint_range=span(x["joint"] for x in cases),
                title_range=span(x["title"] for x in cases),
                net_lower_range=span(x["net_bounds"][0] for x in cases),
                net_upper_range=span(x["net_bounds"][1] for x in cases),
                f1_joint_differences=sum(x["f1_sign"] != sign(x["joint"]) for x in cases))


def run(data):
    plan = data.json("data/final/_near/movies/plan.json", True)
    result = {}
    for name, report in verify_joint.run(data.movies).items():
        left, right = report["outputs"]
        require((left["label"], right["label"]) == PROMPTS, "Unexpected prompt order")
        a, b = left["states"], right["states"]
        groups = [[str(i) for i in block if str(i) in a] for block in plan["chunk_rows"]["1"]]
        keys = [k for group in groups for k in group]
        require(len(groups) == 19 and all(len(g) == 3 for g in groups)
                and len(set(keys)) == 57 and set(keys) == a.keys() == b.keys(), "Unpaired targets")

        def omit(numbers):
            return compare([(a[k], b[k]) for h, group in enumerate(groups, 1)
                            if h not in numbers for k in group])

        full = omit(())
        one = {h: omit((h,)) for h in range(1, 20)}
        two = [omit(pair) for pair in combinations(one, 2)]
        single = summary(one.values())
        single["f1_joint_disagreements"] = [h for h, r in one.items() if r["f1_sign"] != sign(r["joint"])]
        net = [full["joint"] - v["joint"] for v in one.values()]
        require(sum(net) == full["joint"], "Mismatched paired sums")
        result[name] = dict(full=full, group_joint_signs=signs(net), omit_one=single,
                            single_cases=one, omit_two=summary(two),
                            unusable_groups=[h for h, group in enumerate(groups, 1)
                                             if any("unusable" in (a[k], b[k]) for k in group)])
    return result
