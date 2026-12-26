"""Exercises the public CLI from a separate working directory."""
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
MOVIES = os.environ.get("CORE_MOVIES_ARCHIVE")


def cli(*args):
    return subprocess.run([sys.executable, "-B", "-S", str(HERE / "score_joint.py"), *args],
                          text=True, capture_output=True)


def save(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


class Joint(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "trial"
        shutil.copytree(HERE / "example/joint", self.root)
        self.config = self.root / "pair.json"
        self.cfg = json.loads(self.config.read_text(encoding="utf-8"))
        self.first, self.second = self.cfg["outputs"]

    def run_case(self, reject=False):
        save(self.config, self.cfg)
        if reject:
            out = self.root / "bad.json"
            result = cli(self.config, "--report", out)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            self.assertFalse(out.exists())
            self.assertEqual(result.stdout, "")
        else:
            result = cli(self.config)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("Aster Lane", result.stdout)
            return json.loads(result.stdout)

    def test_four_outcomes_and_direction(self):
        r = self.run_case()
        self.assertEqual((r["eligible"], r["cohort"]), (4, "fixed"))
        x, y = r["outputs"]
        self.assertEqual(x["states"], dict(a="TK", b="TR", c="UK", d="XM"))
        self.assertEqual(y["states"], dict(a="TK", b="TK", c="UK", d="XM"))
        self.assertEqual((x["title"], x["joint"], y["title"], y["joint"]), (2, 1, 2, 2))
        self.assertEqual((x["directed"], x["kept"], x["other"]), (1, 2, 1))
        self.assertEqual(r["comparison"]["keys"],
                         dict(both=["a"], lost=[], gained=["b"], neither=["c", "d"]))
        self.assertEqual(r["comparison"]["gained_from_directed"], ["b"])
        self.cfg["outputs"].reverse()
        self.assertEqual(self.run_case()["comparison"]["keys"]["lost"], ["b"])

    def test_empty_is_not_missing(self):
        self.cfg["outputs"] = [self.first]
        save(self.root / "left.json", [])
        self.first.update(missing=["a"], unusable=["b"])
        r = self.run_case()
        self.assertNotIn("comparison", r)
        self.assertEqual(r["eligible"], 4)
        x, = r["outputs"]
        self.assertEqual(x["states"], dict(a="missing", b="unusable", c="UK", d="UK"))
        self.assertEqual((x["usable"], x["kept"], x["joint"]), (2, 2, 0))

    def test_screen_complete_and_bound_to_cleaner(self):
        self.cfg.update(cohort="screened", screen="screen.json")
        self.run_case(True)
        known = dict(a=False, b=True, c=False, d=False)
        for cleaner, flags in [("someone else", known), ("demo", {"b": True}),
                               ("demo", dict(known, z=True)), ("demo", dict(known, a=1)),
                               ("demo", dict(known, b=False))]:
            save(self.root / "screen.json", dict(cleaner=cleaner, known=flags))
            self.run_case(True)
        save(self.root / "screen.json", dict(cleaner="demo", known=known))
        r = self.run_case()
        self.assertEqual((r["eligible"], r["outputs"][0]["states"]), (1, {"b": "TR"}))
        self.cfg["cohort"] = "fixed"
        self.run_case(True)

    def test_invalid_edits(self):
        for edits in [[["a", "Name", "one"]]*2, [["x", "Name", "one"]],
                      [[0, "Name", "x"]], [["a", "row_id", "b"]], [["a", "Bad", "x"]],
                      [["a", "Name", 2]], {}, [None]]:
            save(self.root / "left.json", edits)
            self.run_case(True)

    def test_unavailable_and_alignment(self):
        for change in [dict(missing=["a"]), dict(unusable=["b"]), dict(missing=["z"]),
                       dict(missing=["c"], unusable=["c"]), dict(missing=["c", "c"]),
                       dict(label=self.second["label"]), dict(repaired="right.csv"),
                       dict(targets=["c"]), dict(screen="x")]:
            self.cfg["outputs"][0] = dict(self.first, **change)
            self.run_case(True)
        self.cfg["outputs"][0] = self.first
        self.second["unusable"] = ["a"]
        self.run_case(True)
        self.second["unusable"] = []
        self.first.pop("missing")
        self.run_case(True)

    def test_table_must_be_complete(self):
        path = self.root / "right.csv"
        rows = path.read_text(encoding="utf-8").splitlines()
        for lines in (rows[:-1], rows+[rows[1]], [rows[0]+",extra"]+rows[1:]):
            path.write_text("\n".join(lines), encoding="utf-8")
            self.run_case(True)

    def test_labels_cannot_silently_change_targets(self):
        for ids in (["a"], ["a", "a", "c", "d"], ["a", "b", "c", "z"], []):
            save(self.root / "targets.json", ids)
            self.run_case(True)
        save(self.root / "targets.json", list("abcd"))
        p = self.root / "labels.json"
        labels = json.loads(p.read_text(encoding="utf-8"))
        for change in (dict(title="X"), dict(assigned="mismatch"), dict(actual=[]),
                       dict(actual=[labels["a"]["assigned"]])):
            save(p, dict(labels, a=dict(labels["a"], **change)))
            self.run_case(True)

    def test_duplicate_json_keys_and_no_overwrite(self):
        path = self.root / "out.json"
        save(path, 7)
        self.assertEqual(cli(self.config, "--report", path).returncode, 2)
        self.assertEqual(path.read_text(encoding="utf-8"), "7")
        self.config.write_text('{"key":"a","key":"b"}', encoding="utf-8")
        self.assertIn("Duplicate JSON key", cli(self.config).stderr)

    def test_missing_archive(self):
        result = cli("--prepare", self.root, "--out", self.root / "job", "--cleaner", "test")
        self.assertIn("BUNDLE.json", result.stderr)
        self.assertFalse((self.root / "job").exists())

    @unittest.skipUnless(MOVIES, "supply CORE_MOVIES_ARCHIVE for the real task")
    def test_prepare(self):
        out = self.root / "job"
        args = ("--prepare", MOVIES, "--out", out, "--cleaner", "demo")
        p = cli(*args)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(cli(*args).returncode, 2)
        with (out / "input.csv").open(encoding="utf-8", newline="") as src:
            rows = list(csv.DictReader(src))
        self.assertEqual([r["row_id"] for r in rows], list(map(str, range(1000))))
        self.assertNotIn("actual", rows[0])
        self.assertNotIn("title", rows[0])
        self.assertEqual(len(json.loads((out / "chunks.json").read_text())), 19)
        self.assertEqual(cli(out / "score.json").returncode, 2)
        save(out / "my-edits.json", [])
        result = cli(out / "score.json")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["cohort"], "fixed")
        self.assertEqual((report["eligible"], report["outputs"][0]["kept"]), (57, 57))
        self.assertEqual(report["outputs"][0]["title"], 0)

    def test_year_positions_and_unnecessary_edits(self):
        result = subprocess.run([sys.executable, "-B", "-S", str(HERE / "pair.py"),
                                 str(HERE / "example/years/pair.json")],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        r = json.loads(result.stdout)
        self.assertEqual((r["all"]["lost"], r["all"]["gained"]), (1, 1))
        self.assertEqual(r["fields"]["Name"]["valid_by_transition"]["MK"], 1)
        years = [c for c in r["cells"] if c["left"]["column"] == "Year"]
        self.assertEqual([c["left"]["key"] for c in years], ["0", "1"])
        self.assertTrue(all(c["same_candidates"] for c in years))
        self.assertEqual([(c["left"]["choice"]["position"], c["right"]["choice"]["position"])
                          for c in years], [(2, 1), (2, 1)])
