"""DeepSeek-V4-Pro, construction 0: direct and location-plus-example outputs on shared cells."""
from collections import Counter, defaultdict

from score import norm
from verify_hospital import TAG, require

RAW = "artifacts/raw_outputs/"


def proposals(data, reply, columns):
    ids, out = reply["rows"], []
    proposals = data.parse(reply["output"])
    require(len(proposals) == reply.get("n_pred", len(proposals)), "Proposal count mismatch")
    for p in proposals:
        try:
            j = int(p["row"]) - 1
        except (TypeError, ValueError):
            continue
        if 0 <= j < len(ids) and p["column"] in columns:
            out.append([ids[j], p["column"], str(p["value"]).strip()])
    return out, len(proposals) - len(out)


def reconstruct(data, ds, cond, name, excluded):
    movie = ds == "movies"
    d, g = [data.table(name + "/" + t, movie) for t in ("dirty", "clean")]
    require(len(d) == len(g) == 1000 and len(d[0]) == len(g[0]), "Unexpected table shape")
    if name == "hospital":
        d = [dict(zip(g[0], row.values())) for row in d]  # Original headers differ.
    require(list(d[0]) == list(g[0]), "Schema mismatch")
    primary = data.json(RAW + f"p2/{TAG}__{name}__k20__spread.json", movie)["chunks"]
    aligned = data.json(RAW + f"aligned/{TAG}__{name}.json", movie)
    require(len(primary) == len(aligned) == 50 and all(len(x["rows"]) == 20 for x in primary)
            and sorted(i for x in primary for i in x["rows"]) == list(range(1000)), "Bad row partition")
    records = (data.w["main"][TAG][ds][cond], data.w["aligned"][ds]["llm"][cond])
    direct_rows, aligned_rows = [{r[0]: r for r in f["rows"]} for f in records]
    require(set(direct_rows) == set(range(1000)) and set(aligned_rows) == direct_rows.keys()-excluded,
            "Witness rows disagree with the training split")
    cells, layout, ignored = {}, {}, 0
    for h, (p, a) in enumerate(zip(primary, aligned)):
        ids = [i for i in p["rows"] if i not in excluded]
        require(ids == a["rows"] and h == a["chunk"], "Unpaired replies")
        direct, rejected = proposals(data, p, g[0])
        ignored += rejected
        fixes, _ = proposals(data, a, g[0])
        require(fixes == a["fixes"], "Recorded corrections differ from reply")
        # Direct drops no-ops before taking the last edit. Aligned takes the final proposal.
        left = {(i, c): norm(v) for i, c, v in direct if norm(v) != norm(d[i][c])}
        right = {(i, c): norm(v) for i, c, v in fixes}
        for i in ids:
            entity = aligned_rows[i][1]
            layout[i] = (h, entity)
            outcomes = []
            for c in data.fields[ds]:
                if d[i][c] == g[i][c]:
                    continue
                original, gold = norm(d[i][c]), norm(g[i][c])
                values = [m.get((i, c), original) for m in (left, right)]
                pair = "".join("U" if v == original else "R" if v == gold else "X" for v in values)
                cells[i, c] = (h, entity, pair)
                outcomes.append(pair)
            for j, r in enumerate((direct_rows[i], aligned_rows[i])):
                require((h, len(outcomes), sum(x[j] == "R" for x in outcomes),
                         sum(x[j] != "U" for x in outcomes)) == (r[2], r[7], r[9], r[10]),
                        f"Cell counts disagree with witness: {ds}/{cond}/{i}")
    require(len(layout) == 980, "Expected 980 shared rows")
    if ds != "hospital":
        pairs = {(e, g[i]["brewery_id"] if ds == "beers" else i) for i, (_, e) in layout.items()}
        require(len({a for a, b in pairs}) == len(pairs) == len({b for a, b in pairs}),
                "Entity grouping differs from input")
    return cells, layout, ignored


def bounds(totals, groups):
    rows = [totals - x for x in groups]
    values = {c: [x[c] for x in rows] for c in "RXU"}
    values["n"] = [sum(x.values()) for x in rows]
    values["X_minus_R"] = [x["X"] - x["R"] for x in rows]
    return {k: [min(v), max(v)] for k, v in values.items() if v}


def describe(rows, n_groups=50):
    transitions = Counter()
    blocks, entities = [Counter() for _ in range(n_groups)], defaultdict(Counter)
    for h, e, pair in rows:
        transitions[pair] += 1
        if pair[0] == "U":
            blocks[h][pair[1]] += 1
            entities[e][pair[1]] += 1
    totals = sum(blocks, Counter())
    return dict(transitions=dict(sorted(transitions.items())),
                direct={c: sum(v for k, v in transitions.items() if k[0] == c) for c in "RXU"},
                aligned={c: sum(v for k, v in transitions.items() if k[1] == c) for c in "RXU"},
                direct_U=dict(n=sum(totals.values()), entities=len(entities), groups=sum(map(bool, blocks)),
                              **{c: totals[c] for c in "RXU"}),
                groups_with_outcome={c: sum(x[c] > 0 for x in blocks) for c in "RXU"},
                max_per_group={c: max(x[c] for x in blocks) for c in "RXU"},
                omit_reply=bounds(totals, blocks), omit_entity=bounds(totals, entities.values()))


def run(data):
    result = {}
    for ds in ("hospital", "beers", "movies"):
        base = "beers_orig" if ds == "beers" else ds
        excluded = set(data.json(RAW + f"aligned/labels_{ds}.json", ds == "movies")[base])
        require(len(excluded) == 20, "Expected 20 example rows")
        names = {"O": base, "W": ds + "_surrogatewords", "S": ds + "_surrogate"}
        scopes = {c: {c} for c in data.fields[ds]}
        scopes["all"] = set(data.fields[ds])
        if ds == "movies":
            scopes.update(credits={"Creator", "Director"}, without_Id=scopes["all"]-{"Id"})
        result[ds] = dict(test_rows=980, paired_groups=50)
        by_cond = {}
        for cond, name in names.items():
            cells, layout, ignored = reconstruct(data, ds, cond, name, excluded)
            signature = (set(cells), {i: v[0] for i, v in layout.items()})
            if cond == "O":
                anchor = signature
            require(anchor == signature, "Error positions or block assignments differ")
            by_cond[cond] = cells
            result[ds][cond] = {k: describe(v for (_, c), v in cells.items() if c in cols)
                                for k, cols in scopes.items()}
            result[ds][cond]["unmapped_direct_proposals"] = ignored
        if ds != "hospital":
            fields = scopes["city" if ds == "beers" else "credits"]
            keys = [k for k in by_cond["O"] if k[1] in fields and
                    all(d[k][2][0] == "U" for d in by_cond.values())]
            common = {cond: describe(cells[k] for k in keys) for cond, cells in by_cond.items()}
            for cond in "WS":
                diff = [sum((by_cond["O"][k][2][1] == "R")-(by_cond[cond][k][2][1] == "R")
                            for k in keys if by_cond["O"][k][0] != h) for h in range(50)]
                common[cond]["O_minus_this_R_omit_reply"] = [min(diff), max(diff)]
            result[ds]["common_U"] = common
    return result
