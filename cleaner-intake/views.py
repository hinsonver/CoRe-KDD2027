"""Optional input-bound masks and evidence strata for new outputs."""
from evidence import Evidence, PeerIndex
from score import input_digest, metrics, norm

# Canonical headers and index keys, verified against the archived Hospital pairs.
HOSPITAL = {
    "O": "c6bd54146cba175e7f45a86d94a264cfc72c916e8440f9d2bb58f17f5ca6cd64",
    "W": "4021cc919da916dd09041298956c484dff4ded05ab3159d3dc3547bcb095e03c",
    "W1": "ca213973b53fc838af19f6c98b4fe4435c11d066d26d0c00b619e7dbe847c1f8",
    "W2": "76502790b1c951c3c2cd3aa2ea6efb8d6f15695327c01ef96e684b3f13509a1a",
    "S": "e951b8e2667c137f422427d74a2491e4a3ed04cc9a5ca1019ac12dd3edb63981",
    "S1": "32299a07bb66763fd55adcbfc1a7243a9d90b49a067790ac9d26c0f85abda285",
    "S2": "68642567222fde5a2a50e3f04b255f7ffd9a630a38d9a25cf42126de21488f90"
}
COUNTY_KEYS = ["9","10","11","12","13","14","15","16","17","18","19","453","454","455","456","457","458","459","460","461","462","463","464","465","466"]
# Direct replies can edit index. The immutable _source_key duplicates the input
# index in this second layout; the digest still binds the exact raw tables.
DIRECT = {
    "O": "6a5cdfbeec831592cb061170975f49371526943bc3196e73ad6aa236b62af0a8",
    "W": "47479271f35a2e183be5a15ff62cfe53a39675dcf7a7df1170a93ad5c40b6947",
    "W1": "d0581bf414ab5ab64e14988dbd91b2282aa91faaa9167fc04bc755ca615f3e84",
    "W2": "717526afd603df568552762c4c8be55c6bd64204c0b25fda6eb25947b77160bf",
    "S": "7b3291debd89eaafae442bfb25bec8221299034f54cc07e55d639d051a79f2b1",
    "S1": "532a00c53e35de1a22c6cbcaa3a0f7d4707f1d229e143556e873582f6b6cf809",
    "S2": "3b11f01650f8f9a081b97e0f14f5672996f8972f01cd4ffa79a9015cbd50f1be",
}
OPTIONS = {"condition", "mask", "entity", "visible", "candidates", "rules"}


def resolve_mask(spec, condition, digest, data):
    if spec == "hospital_county":
        name = {"W0": "W", "S0": "S"}.get(condition, condition)
        if digest not in (HOSPITAL.get(name), DIRECT.get(name)):
            raise ValueError("Hospital county mask requires the matching O, W or S inputs and seed")
        return {(i, "CountyName") for i in COUNTY_KEYS}
    if not isinstance(spec, dict) or set(spec) != {"condition", "fingerprint", "cells"}:
        raise ValueError("Expected hospital_county or a condition, fingerprint and cells")
    if spec["condition"] != condition or spec["fingerprint"] != digest:
        raise ValueError("Mask does not match the condition or the input fingerprint")
    if not isinstance(spec["cells"], list) or not spec["cells"]:
        raise ValueError("Mask cells must be a nonempty list")
    cells = set()
    for item in spec["cells"]:
        if (not isinstance(item, (tuple, list)) or len(item) != 2 or
                not all(isinstance(x, str) for x in item) or
                item[0] not in data.dirty or item[1] not in data.columns or tuple(item) in cells):
            raise ValueError("Expected a unique [row key, data column] per masked cell")
        cells.add(tuple(item))
    return cells


class View:
    """Configuration and input-only rules shared by the two scoring populations."""
    def __init__(self, data, key, opts, side=None):
        if not isinstance(opts, dict) or opts.keys() - OPTIONS:
            raise ValueError("Unknown diagnostics option or invalid object")
        self.data = data
        self.condition = opts.get("condition", side and side["condition"])
        if not isinstance(self.condition, str) or not self.condition.strip():
            raise ValueError("Specify the diagnostics condition")
        if side is not None and self.condition != side["condition"]:
            raise ValueError("Diagnostics condition differs from side")
        self.digest = input_digest(data, key)
        self.mask = (resolve_mask(opts["mask"], self.condition, self.digest, data)
                     if "mask" in opts else set())
        self.active = {p for p in self.mask if p[0] not in data.skip}
        self.inputs = {}
        for source in (side or {}, opts):
            for field in ("entity", "visible", "candidates"):
                if field in source:
                    if field in self.inputs:
                        raise ValueError("Duplicate evidence setting: " + field)
                    self.inputs[field] = source[field]
        if ("visible" in self.inputs) != ("entity" in self.inputs):
            raise ValueError("Specify entity and visible together")
        self.rules = None
        if "rules" in opts:
            from strata import Rules
            if isinstance(opts["rules"], dict) and opts["rules"].get("hospital_s"):
                seed = "S" if self.condition == "S0" else self.condition
                if (seed not in ("S", "S1", "S2") or
                        self.digest not in (HOSPITAL[seed], DIRECT[seed])):
                    raise ValueError("Hospital spelling requires matching S inputs and seed")
            self.rules = Rules(data, opts["rules"])
            self.beers = opts["rules"].get("beers", False)
            choices = self.rules.candidates()
            if choices:
                manual = self.inputs.get("candidates", [])
                if not isinstance(manual, list):
                    raise ValueError("Expected a list of candidates")
                self.inputs["candidates"] = manual + list(choices)

    def start(self, omitted, peers, result, paired=False):
        self.evidence = Evidence(self.inputs, self.data, peers, result)
        self.paired = paired
        self.info = result["diagnostics"] = dict(
            condition=self.condition, fingerprint=self.digest, mask_cells=len(self.mask),
            eligible_mask_cells=len(self.active), removed_cells=len(omitted),
            by_tag={}, sources={}, valid_edits=0)
        if not paired:
            self.info["cells"] = []
        if self.rules is not None:
            ids = [i for i in self.rules.location_rows()
                   if (i, "city") not in omitted and (i, "state") not in omitted]
            if ids or self.beers:
                a = {i for i in ids if self.data.state(i, "city") == "R"}
                b = {i for i in ids if self.data.state(i, "state") == "R"}
                self.info["city_state"] = dict(rows=len(ids), city=len(a), state=len(b),
                                               both=len(a & b))

    def annotate(self, cell, transition=None):
        choices = self.evidence.annotate(cell)
        state = cell["state"]
        if state in "KM":
            self.info["valid_edits"] += state == "M"
            return choices
        i, c = cell["key"], cell["column"]
        tags = {}
        if "peers" in cell:
            k = "peer:" + cell["peers"]["support"]
            tags[k] = "Other visible dirty rows with the same raw entity key, same column"
        if choices:
            k = "candidate:in" if cell["choice"]["reference_in_list"] else "candidate:out"
            tags[k] = "Reference membership in the supplied or input-derived ordered choices"
        if self.rules is not None:
            from strata import SOURCES
            for tag in self.rules.labels(i, c):
                tags[tag] = SOURCES[tag]
        if norm(self.data.dirty[i][c]) == norm(self.data.gold[i][c]):
            tags["normalized_equal"] = "Raw strings differ but the scorer ignores the difference"
        if not tags:
            tags["unclassified"] = "No applicable rule supplied; recoverability is unknown"
        cell["tags"] = sorted(tags)
        if not self.paired:
            self.info["cells"].append(cell)
        self.info["sources"].update(tags)
        for tag in cell["tags"]:
            group = self.info["by_tag"].setdefault(tag, dict(errors=0, U=0, X=0, R=0))
            group["errors"] += 1
            group[state] += 1
            group["repair_rate"] = group["R"] / group["errors"]
            if transition is not None:
                a, b = transition
                group["lost"] = group.get("lost", 0) + int(a == "R" and b != "R")
                group["gained"] = group.get("gained", 0) + int(a != "R" and b == "R")
        return choices


def single(data, key, opts):
    view = View(data, key, opts)
    settings = view.inputs
    peers = (PeerIndex(data, settings["entity"], settings["visible"])
             if "entity" in settings else None)

    def run(omitted):
        out = metrics(data, omitted)
        view.start(omitted, peers, out)
        for i in sorted(data.dirty.keys() - data.skip):
            for c in sorted(data.columns):
                if (i, c) not in omitted:
                    state = data.state(i, c)
                    if state != "K":
                        view.annotate(dict(key=i, column=c, state=state))
        return out

    result = run(set())
    if view.mask:
        result["filtered"] = run(view.active)
    return result
