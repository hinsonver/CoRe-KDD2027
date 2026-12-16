"""Offline public intake contract. Run: python3 -B -m unittest test_score."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
SCORER = HERE / "score.py"


def row(uid, name, city):
    return {"uid": uid, "name": name, "city": city}


class ScoreContract(unittest.TestCase):
    def setUp(self):
        self.assertTrue(SCORER.is_file(), "public scorer not implemented")
        spec = importlib.util.spec_from_file_location("public_score", SCORER)
        self.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.mod)
        self.dirty = [row("a", "oops", "B, C"), row("b", "correct", "wrong"),
                      row("c", "case", "keep"), row("dev", "wrong", "place")]
        self.gold = [row("b", "correct", "right"), row("dev", "right", "place"),
                     row("c", "CASE", "keep"), row("a", "OK", "B, C")]

    def run_score(self, **kwargs):
        return self.mod.score(self.dirty, self.gold, key="uid", identity=["name"],
                              exclude=["dev"], **kwargs)

    def test_edit_and_reordered_table_agree(self):
        edits = [("a", "name", "bad"), ("a", "name", " ok "), ("a", "name", "OOPS"),
                 ("b", "name", "mis-edit"), ("b", "city", "still wrong"),
                 ("a", "city", " B ,c "), ("c", "name", "CASE"), ("dev", "city", "ignored")]
        repaired = [row("c", "CASE", "keep"), row("b", "mis-edit", "still wrong"),
                    row("a", " ok ", " B ,c "), row("dev", "wrong", "ignored")]
        out = self.run_score(edits=edits)
        self.assertEqual(out, self.run_score(repaired=repaired))
        self.assertEqual((out["scored_rows"], out["excluded_rows"]), (3, 1))
        self.assertEqual(out["all"], dict(errors=3, predicted=3, detected=2, repaired=1,
                                         mis_edits=1, repair_f1=1/3, detect_f1=2/3))
        self.assertEqual(out["identity"]["errors"], 2)
        self.assertEqual(out["identity"]["mis_edits"], 1)
        self.assertEqual(out["other"]["detected"], 1)

    def test_empty_prediction_is_valid_not_a_missing_prediction(self):
        self.assertEqual(self.run_score(edits=[])["all"]["repair_f1"], 0)
        with self.assertRaises(ValueError):
            self.run_score()
        with self.assertRaises(ValueError):
            self.run_score(edits=[], repaired=self.dirty)

    def test_empty_error_and_prediction_sets(self):
        out = self.mod.score(self.dirty, self.dirty, key="uid", edits=[])
        self.assertTrue(all(v == 0 for v in out["all"].values()))

    def test_output_and_reference_must_match_schema_and_key_set(self):
        invalid = [
            [], self.dirty[:-1], self.dirty + [row("x", "a", "b")],
            [self.dirty[0], *self.dirty[0:3]],
            [row("new", "x", "x"), *self.dirty[1:]],
            [row("", "x", "x"), *self.dirty[1:]],
            [row("   ", "x", "x"), *self.dirty[1:]],
            [dict(uid="a", name="x", extra="x"), *self.dirty[1:]],
            [row("a", None, "x"), *self.dirty[1:]],
        ]
        for rows in invalid:
            for which in ["dirty", "reference", "repaired"]:
                with self.subTest(which=which, rows=rows), self.assertRaises(ValueError):
                    d, c, p = (rows if n == which else self.dirty
                               for n in ["dirty", "reference", "repaired"])
                    self.mod.score(d, c, key="uid", repaired=p)

    def test_invalid_edits_including_those_on_excluded_rows_never_silently_drop(self):
        for edits in [[("a", "name")], [("ax", "name", "x")], [("dev", "oops", "x")],
                      [("a", "uid", "x")], [("a", "name", 3)], [(0, "name", "x")],
                      ["abc"], [{"id": "a", "column": "name", "value": "x"}], {}]:
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                self.run_score(edits=edits)

    def test_unknown_configuration_rejected(self):
        for kwargs in [{"key": "no"}, {"key": "uid", "exclude": ["x"]},
                       {"key": "uid", "identity": ["unknown"]},
                       {"key": "uid", "identity": ["uid"]},
                       {"key": "uid", "exclude": "a"}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.mod.score(self.dirty, self.gold, edits=[], **kwargs)

    def test_file_inputs_and_cli(self):
        with tempfile.TemporaryDirectory(dir=HERE) as work:
            root = Path(work)
            dirty, ref, output, edits = (root / n for n in ("d.csv", "r.csv", "o.csv", "e.json"))
            dirty.write_text('id,col\na,wrong\nb,"x, y"\n', encoding="utf-8")
            ref.write_text('col,id\nright,a\n"x, y",b\n', encoding="utf-8")
            output.write_text('id,col\nb,"x, y"\na,right\n', encoding="utf-8")
            edits.write_text('[["a","col","right"]]', encoding="utf-8")
            base = [sys.executable, "-B", str(SCORER), "--dirty", str(dirty), "--reference",
                    str(ref), "--key", "id", "--identity", "col", "--exclude", "b"]
            for arg, path in (("--edits", edits), ("--repaired", output)):
                result = subprocess.run(base + [arg, str(path)], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout)["identity"]["repaired"], 1)
            for invalid in ["", "id,col\n", "id,id\na,x\n", "id,\na,1\n",
                            "id,col\na\n", "id,col\na,x,oops\n", 'id,col\na,"unterminated']:
                output.write_text(invalid, encoding="utf-8")
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    self.mod.read_csv(output)


if __name__ == "__main__":
    unittest.main()
