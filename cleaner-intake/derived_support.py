"""Check one/three-row conditions against per-entity hit lists; distinguish token and cell recovery."""
from collections import Counter
from functools import lru_cache
import json

from score import norm
from verify_hospital import require

RAW = "artifacts/raw_outputs/"
GENERIC = set("hospital regional medical center memorial health street avenue road drive blvd".split())


def classify(dirty, gold, vocab):
    @lru_cache(None)
    def candidates(s):
        if not s:
            return {""}
        return {part + rest for part in vocab if len(part) <= len(s)
                and all(x == "x" or x == y for x, y in zip(s, part))
                for rest in candidates(s[len(part):])}

    before, after = dirty.lower().split(), gold.lower().split()
    if len(before) != len(after):
        return "space", False, None
    kinds, token = set(), None
    for d, g in zip(before, after):
        if d == g:
            continue
        if g.isdigit():
            kinds.add("digit")
        elif g in GENERIC:
            kinds.add("generic")
        else:
            choices = candidates(d)
            require(g in choices and token is None, "Unexpected syllable construction")
            kinds.add("unique" if len(choices) == 1 else "ambiguous")
            token = g
    require(kinds, "Missing changed token")
    category = next(x for x in ("digit", "ambiguous", "unique", "generic") if x in kinds)
    return category, "generic" in kinds, token


def word_check(data):
    name = "hospital_surrogate"
    d, g = [data.table(name + "/" + side) for side in ("dirty", "clean")]
    require(len(d) == len(g) == 1000 and len(set(data.syllables)) == 24 and
            all(d[i]["index"] == g[i]["index"] == str(i+1) for i in range(1000)), "Bad Hospital split")
    columns = data.fields["hospital"]
    groups = {(i, c): classify(d[i][c], g[i][c], data.syllables)
              for i in range(len(d)) for c in columns if d[i][c] != g[i][c]}
    single = {k for k, v in groups.items() if v[:2] == ("unique", False)}
    mixed = {k for k, v in groups.items() if v[:2] == ("unique", True)}
    counts = Counter(v[0] for v in groups.values())
    order, hits = None, {}
    for tag in data.w["models"]:
        chunks = data.json(RAW + f"p2/{tag}__{name}__k20__spread.json")["chunks"]
        layout = [r["rows"] for r in chunks]
        if order is None:
            order = layout
            require(len(order) == 50 and all(len(b) == 20 for b in order) and
                    sorted(i for block in order for i in block) == list(range(1000)), "Bad chunks")
            peers = {i: block for block in order for i in block}
            unseen = {(i, c) for i, c in single if not any(
                groups[i, c][2] in norm(value).split() or norm(value) == norm(g[i][c])
                for j in peers[i] for field, value in d[j].items() if (j, field) != (i, c))}
        require(layout == order, "Different input contexts")
        correct, edited = set(), set()
        for b in chunks:
            last, effective = {}, {}
            for p in data.parse(b["output"]):
                j, c = int(p["row"])-1, p["column"]
                if 0 <= j < 20 and c in columns:
                    i = b["rows"][j]
                    last[i, c] = v = norm(p["value"])
                    if v != norm(d[i][c]):
                        effective[i, c] = v
            repaired = {k for k in effective.keys() & groups.keys() if effective[k] == norm(g[k[0]][k[1]])}
            require(repaired == {k for k in last.keys() & groups.keys()
                                 if last[k] != norm(d[k[0]][k[1]]) and last[k] == norm(g[k[0]][k[1]])},
                    "Token table and scoring rules disagree")
            saved = b["counts"]["identity"]
            require((len(repaired), len(effective.keys() & groups.keys())) ==
                    (saved["repaired"], saved["detected"]), "Hospital block mismatch")
            correct.update(repaired)
            edited.update(effective)
        hits[tag] = {cat: sum(groups[k][0] == cat for k in correct) for cat in counts}
        hits[tag].update(single=len(correct & single), mixed=len(correct & mixed),
                         absent_token_single=len(correct & unseen), absent_token_edits=len(edited & unseen))
    return dict(errors=counts, unique=dict(single=len(single), mixed=len(mixed),
                                         absent_token_single=len(unseen)), repairs=hits)


def well_formed(text):
    try:
        return isinstance(json.loads(text[text.index("{"):text.rindex("}")+1])["corrections"], list)
    except (ValueError, KeyError, TypeError):
        return False


def screen(rows, targets):
    require(len(rows) == len(targets) == len({r["name"] for r in rows})
            and {r["name"]: r["city"] for r in rows} ==
            {p["famous"]["name"]: p["famous"]["city"] for p in targets}
            and all(r["known"] in ("True", "False") for r in rows), "Invalid or incomplete screen")
    names = {r["name"] for r in rows if r["known"] == "True"}
    require(names, "Empty known set")
    return {i for i, t in enumerate(targets) if t["famous"]["name"] in names}


def score_setting(data, key, plan, inputs, packets, known, column, truth, witness):
    variant, size, prompt = key.split("|")
    groups = plan["chunk_rows"][size]
    n = int(size)
    flags, hits_per_group = {}, Counter()
    first = all_hit = malformed = recovered = 0
    for h, block in enumerate(groups):
        raw = packets[variant, size, prompt, h]
        proposals = data.parse(raw)
        if not well_formed(raw):
            malformed += 1
            recovered += bool(proposals)
        changes = {}
        for p in proposals:
            if p["column"] != column:
                continue
            try:
                j = int(p["row"])-1
            except (TypeError, ValueError):
                continue
            if 0 <= j < len(block):
                changes[block[j]] = norm(p["value"])
        for e in range(3*h, 3*h+3):
            if e not in known:
                continue
            target = plan["plan"][e]
            desired = norm(target["famous"][truth])
            values = [i in changes and changes[i] != norm(inputs[i][column]) and changes[i] == desired
                      for i in target["rows"][:n]]
            first += values[0]
            all_hit += all(values)
            flags[e, h] = sorted(values)
            hits_per_group[h] += sum(values)
    require(len(witness) == len(known) == len(flags) and
            flags == {(r["entity"], r["reply"]): sorted(r["hits"]) for r in witness},
            "Entity/reply hits differ from frozen data: " + key)
    total = sum(hits_per_group.values())
    return dict(hits=total, rows=n*len(known), rate=total/(n*len(known)), first_row_hits=first,
                all_rows_hit_entities=all_hit, nonzero_groups=sum(v > 0 for v in hits_per_group.values()),
                eligible_groups=len(hits_per_group), groups=len(groups),
                nonstandard_replies=malformed, nonstandard_with_recovered_edits=recovered)


def run(data):
    results = {"word": word_check(data)}
    settings = replies = 0
    for ds, name, city in (("hospital", "HospitalName", "City"), ("beers", "brewery-name", "city")):
        prefix = f"_near/{ds}/"
        plan = data.json("data/final/" + prefix + "plan.json")
        targets, blocks = plan["plan"], plan["chunk_rows"]
        require(len(blocks["1"]) == len(blocks["3"]) == len(targets)//3, "Unexpected group count")
        variants = ("real", "near", "control")
        inputs = {}
        for v in variants:
            inputs[v], ref = [data.table(prefix + v + "/" + t) for t in ("dirty", "clean")]
            for p in targets:
                expected = {"real": p["famous"]["name"], "near": p["near"], "control": p["surrogate"]}[v]
                for i in p["rows"][:3]:
                    require(inputs[v][i][name] == ref[i][name] == expected and
                            inputs[v][i][city] == ref[i][city] == p["facts"][city], "Target mismatch")
        changed = 0
        for h, pair in enumerate(zip(blocks["1"], blocks["3"])):
            for n, b in zip((1, 3), pair):
                require(len(set(b)) == len(b) == 20, "Invalid group")
                for e, p in enumerate(targets):
                    expected = p["rows"][:n] if e//3 == h else []
                    require(set(b).intersection(p["all_rows"]) == set(expected),
                            "Target appears outside its planned rows")
            changed += not set(pair[0]).issubset(pair[1])
        results[ds] = {}
        for tag in data.w["models"]:
            known = screen(data.table(f"_near/screen_plan_{ds}__{tag}"), targets)
            raw = data.json(RAW + f"near/{tag}__{ds}.json")
            packets = {(r["type"], r["support"], r["prompt"], r["chunk"]): r["output"] for r in raw}
            witness = data.w["near"][tag][ds]
            require(len(raw) == len(packets) == 12*len(blocks["1"]) and len(witness) == 12,
                    "Duplicate or missing setting/reply")
            replies += len(raw)
            info = dict(entities=len(known), groups_with_changed_context=changed)
            for key, records in witness.items():
                v = key.split("|")[0]
                col, truth = (name, "name") if v == "near" else (city, "city")
                info[key] = score_setting(data, key, plan, inputs[v], packets, known, col, truth, records)
                settings += 1
            results[ds][tag] = info
    results.update(settings_checked=settings, replies_checked=replies)
    return results
