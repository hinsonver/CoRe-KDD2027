"""Checks with invented records; no historical files needed."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import score

HERE = Path(__file__).resolve().parent


def case(name="original"):
    return dict(condition=name, kind="original" if name == "original" else "surrogate",
                cohort="ward", cleaner="demo", information="same test rows", key="id",
                identity=["name"], exclude=["dev"],
                dirty=[dict(id=k, name=x, site=s) for k, x, s in
                       [("a","typo","1"), ("b","OK","1"), ("c","bad","2"), ("dev","OK","1")]],
                reference=[dict(id=k, name=x, site=s) for k, x, s in
                           [("a","OK","1"), ("b","OK","1"), ("c","yes","2"), ("dev","OK","1")]],
                edits=[])


def compare(left, right, **kw):
    from pair import compare as run
    return run(left, right, **dict({"rows":"same", "columns":"same", "vary":["name"]}, **kw))


class PairTest(unittest.TestCase):
    def setUp(self):
        self.a, self.b = case(), case("word")

    def test_cli_and_relative_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)/"out.json"
            cmd = [sys.executable, "-B", str(HERE/"pair.py"), str(HERE/"example/pair.json"),
                   "--report", str(dest)]
            result = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(dest.read_text(encoding="utf-8"))
            t = report["all"]
            self.assertEqual((t["errors"], t["gained"], t["lost"], t["both_repaired"]), (3,1,1,0))
            self.assertEqual([t["errors_by_transition"][x] for x in ("RX","XR","UU")], [1,1,1])
            self.assertEqual(t["valid_by_transition"], {"KK":4,"KM":0,"MK":1,"MM":0})
            self.assertEqual(report["fields"]["city"]["valid_by_transition"]["MK"], 1)
            self.assertEqual(len(report["cells"]), 4)
            self.assertNotIn("peers", report["cells"][0]["left"])
            self.assertNotIn("choice", report["cells"][0]["right"])
            second = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True)
            self.assertEqual(second.returncode, 2)
            self.assertEqual(json.loads(dest.read_text(encoding="utf-8")), report)

    def test_equivalence_and_exclusions(self):
        self.a["edits"] = [["a","name","no"], ["a","name"," ok "], ["a","name","typo"],
                           ["b","name","yes"], ["dev","site","wrong"]]
        del self.b["edits"]
        self.b["repaired"] = list(reversed(copy.deepcopy(self.b["dirty"])))
        self.b["repaired"][1]["name"] = " yes "
        self.b["repaired"][2]["name"] = "incorrect"
        r = compare(self.a, self.b)
        for name, data in [("left", self.a),("right", self.b)]:
            args = {k:data[k] for k in ("dirty","reference","key","identity","exclude","edits","repaired") if k in data}
            self.assertEqual(r[name]["scores"], score.score(**args))
        self.assertEqual(r["all"]["valid_by_transition"]["MM"], 1)
        self.assertEqual(r["all"]["errors_by_transition"]["RU"], 1)
        self.assertEqual(r["identity"]["gained"], 1)
        self.assertEqual(r["other"]["valid"], 3)
        self.assertEqual({c["left"]["key"] for c in r["cells"]}, {"a","b","c"})

    def test_explicit_bijections_and_keyed_cells(self):
        for table in ("dirty","reference"):
            for row in self.b[table]:
                row["id"] += "!"
                row["label"] = row.pop("name")
        self.b.update(exclude=["dev!"],identity=["label"],edits=[["a!","label","OK"]])
        rows = {k:k+"!" for k in ("a","b","c","dev")}
        cols = {"site":"site","name":"label"}
        result = compare(self.a,self.b, rows=rows, columns=cols)
        right = result["cells"][0]["right"]
        self.assertEqual((right["key"],right["column"],right["state"]), ("a!","label","R"))
        for bad in (dict(rows,a="b!"),dict(rows,a="missing"),dict(rows, extra="a!"),{}):
            with self.assertRaises(ValueError):
                compare(self.a,self.b,rows=bad,columns=cols)

    def test_reject_misalignment_and_unsupported_context(self):
        for change in (dict(cohort="different"),dict(cleaner="other"),dict(kind="fresh"),
                       dict(condition="F"),dict(condition="original"),dict(information="more labels"),
                       dict(exclude=["a"]),dict(identity=[]),dict(key="other"),dict(exclud=["dev"]),
                       dict(edits=None),dict(dirty=self.b["dirty"][:-1])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare(self.a,dict(self.b,**change))
        for options in (dict(rows="offset"),dict(columns={"name":"site","site":"site"}),dict(vary=["typo"])):
            with self.assertRaises(ValueError):
                compare(self.a,self.b,**options)
        self.b["dirty"][0]["name"] = "OK"
        self.b["dirty"][1]["name"] = "bad"
        with self.assertRaisesRegex(ValueError,"error"):
            compare(self.a,self.b)
        self.b = case("word")
        for table in ("dirty","reference"):
            self.b[table][1]["site"] = "2"
        with self.assertRaisesRegex(ValueError,"invariant"):
            compare(self.a,self.b)

    def test_peer_coverage_uses_only_other_visible_dirty_records(self):
        for side in (self.a, self.b):
            side.update(entity="site", visible="test")
        self.b["edits"] = [["a","name","wrong"], ["b","name","bad"]]
        r = compare(self.a,self.b)
        self.assertEqual(r["right"]["coverage"], dict(present=1, absent=1, target_key=0, damaged_key=0, missing_key=0))
        self.assertEqual(r["right"]["screen"]["conflict"], 2)
        p = r["cells"][0]["right"]["peers"]
        self.assertEqual((p["n"],p["gold_hits"],p["output_hits"],p["screen"]), (1,1,0,"conflict"))
        for side in (self.a,self.b):
            side["visible"] = [["a"],["b","c"]]
        r = compare(self.a,self.b)
        self.assertEqual(r["right"]["coverage"]["present"], 0)
        self.assertEqual(r["right"]["screen"]["no_peer"], 2)
        self.b["visible"] = [["a","b"],["c"]]
        with self.assertRaisesRegex(ValueError, "visible"):
            compare(self.a,self.b)

    def test_entity_key_is_not_imputed_from_gold(self):
        for side in (self.a,self.b):
            side.update(entity="site", visible="test", edits=[["a","site","1"]])
            side["dirty"][0]["site"] = "2"
            side["dirty"][2]["site"] = side["reference"][2]["site"] = ""
        r = compare(self.a,self.b)
        self.assertEqual(r["left"]["coverage"], dict(target_key=1,damaged_key=1,missing_key=1,present=0,absent=0))
        self.assertEqual(r["left"]["screen"]["target_key"],1)
        self.assertNotIn("gold_hits",r["cells"][0]["left"]["peers"])

    def test_incomplete_or_overlapping_visibility(self):
        for options in (dict(entity="site"),dict(visible="test"),dict(entity="unknown",visible="test"),
                        dict(entity="site",visible=[["a","b"],["b","c"]]),
                        dict(entity="site",visible=[["a","b","dev"]])):
            with self.subTest(options=options), self.assertRaises(ValueError):
                compare(dict(self.a,**options),dict(self.b,**options))

    def test_candidate_positions_must_be_declared(self):
        for side in (self.a,self.b):
            side["candidates"] = [["a","name",["one"," OK ","three"]],["c","name",["no"]]]
        self.a["edits"] = [["a","name","ok"]]
        self.b["edits"] = [["a","name","one"],["c","name","yes"]]
        r = compare(self.a,self.b)
        x,y = r["cells"]
        self.assertEqual(x["left"]["choice"], {"position":2,"reference_in_list":True})
        self.assertEqual(x["right"]["choice"]["position"],1)
        self.assertEqual(y["left"]["choice"]["position"],"unchanged")
        self.assertEqual(y["right"]["choice"], {"position":"outside","reference_in_list":False})
        self.assertEqual(x["same_candidates"], True)
        self.b["candidates"][0][2].reverse()
        self.assertFalse(compare(self.a,self.b)["cells"][0]["same_candidates"])
        for bad in ([["a","name",["x"," X "]]], [["dev","name",["x"]]], [["a","name",[]]],
                    [["b","site",["1"]]], [["a","name",["x"]]]*2):
            with self.assertRaises(ValueError):
                compare(dict(self.a,candidates=bad), self.b)

    def test_complete_transition_matrices(self):
        a,b = self.a,self.b
        for side in (a,b):
            side.update(dirty=[],reference=[],edits=[],exclude=[])
        for alphabet in ("UXR","KM"):
            for x in alphabet:
                for y in alphabet:
                    for side,state in ((a,x),(b,y)):
                        side["dirty"].append(dict(id=x+y,name="old"))
                        side["reference"].append(dict(id=x+y,name="new" if alphabet=="UXR" else "old"))
                        if state in "XRM":
                            side["edits"].append([x+y,"name","new" if state=="R" else "wrong"])
        r = compare(a,b)
        self.assertEqual(r["fields"]["name"],r["all"])
        for key,n in (("valid_by_transition",4),("errors_by_transition",9)):
            self.assertEqual(list(r["all"][key].values()),[1]*n)
        self.assertEqual((r["all"]["lost"],r["all"]["gained"]), (2,2))

    def test_duplicate_mapping_is_not_last_key_wins(self):
        from pair import from_file
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"invalid.json"
            path.write_text('{"rows":{"a":"1","a":"2"}}',encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"Duplicate JSON key"):
                from_file(path)

    def test_excluding_target_can_change_majority(self):
        for side in (self.a,self.b):
            side.update(exclude=[],entity="site",visible="test",edits=[["a","name","OK"]])
            for table in (side["dirty"],side["reference"]):
                table[2]["site"] = "1"
                table[3]["name"] = "bad"
            side["dirty"][0]["name"] = "OK"
            side["reference"][0]["name"] = "bad"
            side["edits"] = [["a","name","other"]]
        r = compare(self.a,self.b)
        p = r["cells"][0]["left"]["peers"]
        self.assertEqual((p["n"],p["gold_hits"],p["screen"]), (3,2,"conflict"))

    def test_no_changes_no_errors_and_empty_scope(self):
        for data in (self.a, self.b):
            data["reference"] = data["dirty"]
        r = compare(self.a,self.b)
        self.assertEqual((r["all"]["valid"], r["all"]["errors"],r["cells"]), (6,0,[]))
        for data in (self.a,self.b):
            data["exclude"] = ["a","b","c","dev"]
        with self.assertRaises(ValueError):
            compare(self.a,self.b)

if __name__ == "__main__":
    unittest.main()
