"""End-to-end tests with optional, local, manifest-verified archives."""
import json
import os
from pathlib import Path
import unittest

import pair
import score
import verify_controls as controls
import verify_county as county
from verify_derived import Inputs
from verify_hospital import Archive, TAG, frozen_parser, verify_groups

ROOT = os.getenv("CORE_TEST_ARCHIVE")
MOVIES = os.getenv("CORE_MOVIES_ARCHIVE")


def keyed(table):
    return [dict(uid=str(i), **row) for i, row in enumerate(table)]


@unittest.skipUnless(ROOT, "set CORE_TEST_ARCHIVE")
class Reuse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ar = Archive(Path(ROOT))
        parse, cls.identity = frozen_parser(cls.ar.file("code/src/probe_clean.py"))
        cls.parse = staticmethod(parse)

    def saved(self, key):
        return json.loads(self.ar.file(county.RAW + key + ".json").read_bytes())

    def proposals(self, saved, gold, keys):
        blocks = saved["chunks"]
        self.assertEqual(sorted(i for b in blocks for i in b["rows"]), list(range(len(keys))))
        for block in blocks:
            proposals = self.parse(block["output"])
            self.assertEqual(len(proposals), block["n_pred"])
            for p in proposals:
                try:
                    pos = int(p["row"]) - 1
                except (TypeError, ValueError):
                    continue
                col = str(p["column"])
                if 0 <= pos < len(block["rows"]) and col in gold[0]:
                    yield keys[block["rows"][pos]], col, str(p["value"])

    def test_county_cell_not_record(self):
        d, g = controls.tables(self.ar, "hospital")
        args = dict(key="index", identity=self.identity,
                    diagnostics=dict(condition="O", mask="hospital_county"))
        edits = [("457", "HospitalOwner", g[456]["HospitalOwner"]),
                 ("457", "CountyName", "jefferson"), ("11", "CountyName", "colbert")]
        repaired = {r["index"]: dict(r) for r in d}
        for i, c, v in edits:
            repaired[i][c] = v
        out = score.score(d, g, edits=edits, **args)
        self.assertEqual(out, score.score(d, g, repaired=list(reversed(list(repaired.values()))), **args))
        for report, expected in ((out, [509,3,2,2]), (out["filtered"], [506,1,1,1])):
            self.assertEqual([report["all"][k] for k in county.COLUMNS], expected)
        self.assertEqual(out["identity"]["errors"], 219)
        self.assertEqual(out["filtered"]["identity"]["errors"], 216)
        dev = self.saved("aligned/labels_hospital")["hospital"]
        aligned = score.score(d, g, edits=[], exclude=[str(i+1) for i in dev], **args)
        self.assertEqual(aligned["identity"]["errors"], 208)
        self.assertEqual(aligned["filtered"]["identity"]["errors"], 205)
        for name in ("hospital_fresh", "hospital_surrogatewords_s2"):
            with self.assertRaises(ValueError):
                score.score(*controls.tables(self.ar, name), edits=[], **args)

    def test_direct_against_county_replay(self):
        ref = county.run(Path(ROOT))["direct"]
        for cond in ref:
            name = {"O":"hospital","W":"hospital_surrogatewords","S":"hospital_surrogate"}[cond[0]]
            if cond[-1] in "12":
                name += "_s" + cond[-1]
            d, g = controls.tables(self.ar, name)
            # Preserve index as a scored field for the direct-output protocol.
            rows = [[dict(r, _source_key=r["index"]) for r in table] for table in (d,g)]
            for tag, model in county.MODELS.items():
                saved = self.saved(f"p2/{tag}__{name}__k20__spread")
                edits = self.proposals(saved, g, [r["index"] for r in g])
                out = score.score(*rows, key="_source_key", identity=self.identity, edits=edits,
                                  diagnostics=dict(condition=cond, mask="hospital_county"))
                for group in ("all","identity"):
                    for pop, result in (("full",out), ("excluded",out["filtered"])):
                        target = ref[cond][model][group][pop]
                        self.assertEqual({k:result[group][k] for k in target}, target)

    def test_tabclean_transitions(self):
        def side(condition, name):
            d,g = controls.tables(self.ar, name)
            def read(file):
                return score.read_csv(self.ar.file(f"{county.RAW}e4/tabclean/{name}/{file}.csv"))
            return dict(condition=condition, kind="original" if condition=="O" else "surrogate",
                        cohort="test", cleaner="TabClean", information="whole table",
                        key="index", dirty=d, reference=g, repaired=read("final_cleaned"),
                        identity=self.identity, exclude=[r["index"] for r in read("dev_dirty")],
                        entity="ProviderNumber", visible="test", diagnostics={"mask":"hospital_county"})

        result = pair.compare(side("O","hospital"), side("W","hospital_surrogatewords"),
                              rows="same", columns="same", vary=self.identity)
        for report, delta in ((result,0), (result["filtered"],3)):
            self.assertEqual(report["all"]["errors"], 423-delta)
            self.assertEqual(report["all"]["both_repaired"], 346-delta)
            self.assertEqual(report["left"]["scores"]["all"]["repaired"], 375-delta)
            self.assertEqual(report["right"]["scores"]["all"]["repaired"], 369-delta)
            self.assertEqual((report["all"]["lost"],report["all"]["gained"]), (29,23))
            info = report["right"]["diagnostics"]
            self.assertEqual(info["eligible_mask_cells"], 24)
            present = info["by_tag"]["peer:present"]
            self.assertEqual([present[k] for k in ("errors","R","X","U","lost")],
                             [295-delta,256-delta,13,26,28])
            self.assertEqual(info["by_tag"]["peer:absent"]["gained"], 17)
            for tag, event, n in (("peer:present", {"RU","RX"}, 28), ("peer:absent", {"UR","XR"}, 17)):
                self.assertEqual(sum(cell["left"]["state"] + cell["right"]["state"] in event
                                     and all(tag in cell[k]["tags"] for k in ("left","right"))
                                     for cell in report["cells"]), n)

    def test_scope_and_spelling(self):
        for cond, name in (("O","hospital"), ("W","hospital_surrogatewords"), ("S","hospital_surrogate")):
            d,g = controls.tables(self.ar,name)
            chunks = self.saved(f"p2/{TAG}__{name}__k20__spread")["chunks"]
            blocks = [[str(i+1) for i in block["rows"]] for block in chunks]
            for scope, expected in (("test",33),(blocks,0)):
                opts = dict(condition=cond,entity="ProviderNumber",visible=scope,
                            rules={"hospital_s":cond=="S"})
                diag = score.score(d,g,key="index",edits=[],diagnostics=opts)["diagnostics"]
                cities = [p for p in diag["cells"] if p["column"]=="City"]
                self.assertEqual(len(cities), 33)
                self.assertEqual(sum("peer:present" in c["tags"] for c in cities), expected)
                if cond == "S":
                    self.assertEqual({t.split(":")[1]:v["errors"] for t,v in diag["by_tag"].items()
                                      if t.startswith("hospital_s:")},
                                     dict(unique_only=77,unique_mixed=18,ambiguous=11,
                                          digit=97,generic=14,space=2))

    def test_beers_locations(self):
        different = 0
        for cond, name in (("O","beers_orig"), ("W","beers_surrogatewords"), ("S","beers_surrogate")):
            d,g = controls.tables(self.ar,name)
            fields = Inputs(Path(ROOT),None).fields["beers"]
            for tag,model in county.MODELS.items():
                saved = self.saved(f"p2/{tag}__{name}__k20__spread")
                edits = list(self.proposals(saved, g, list(map(str,range(len(g))))))
                out = score.score(keyed(d),keyed(g),key="uid",edits=edits,identity=fields,
                                  diagnostics=dict(condition=cond,rules={"beers":True}))
                verify_groups(out,saved["summary"],name+model,metrics=False)
                diag = out["diagnostics"]
                self.assertEqual(diag["by_tag"]["beers:location"]["errors"],254)
                self.assertEqual(diag["by_tag"]["beers:abv_suffix"]["errors"],262)
                self.assertEqual(diag["by_tag"]["beers:abv_compact"]["errors"],311)
                counts = diag["city_state"]
                self.assertEqual(counts["rows"],127)
                different += counts["city"] != counts["both"]
                values = { (int(i),c):score.norm(v) for i,c,v in edits
                           if score.norm(v)!=score.norm(d[int(i)][c]) }
                fixed = [{i for i,row in enumerate(g) if d[i][c]!=row[c]
                          and values.get((i,c))==score.norm(row[c])} for c in ("city","state")]
                self.assertEqual(counts, dict(rows=127,city=len(fixed[0]),state=len(fixed[1]),
                                              both=len(fixed[0] & fixed[1])))
        self.assertEqual(different,11)

    @unittest.skipUnless(MOVIES, "set CORE_MOVIES_ARCHIVE")
    def test_movie_evidence(self):
        data = Inputs(Path(ROOT),Path(MOVIES))
        for cond,name in (("O","movies"),("W","movies_surrogatewords")):
            d,g = [keyed(data.table(name+"/"+side,True)) for side in ("dirty","clean")]
            edits = [(r["uid"],"Year",r["Year"].split()[1]) for r in d if len(r["Year"].split())==3]
            opts = dict(condition=cond,rules=dict(movies=True,unmapped_ids=["Id"] if cond=="W" else []))
            out = score.score(d,g,key="uid",edits=edits,diagnostics=opts)
            tags = out["diagnostics"]["by_tag"]
            for tag,n in (("movies:year",190), ("movies:grouping",768), ("movies:dot_zero",74),
                          ("normalized_equal",5), ("candidate:in",190)):
                self.assertEqual(tags[tag]["errors"], n)
            self.assertEqual(tags["movies:year"]["R"],167)
            self.assertEqual(tags.get("id:unmapped",{}).get("errors",0),190 if cond=="W" else 0)
