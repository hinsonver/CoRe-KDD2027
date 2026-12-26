"""Public CLI acceptance plus checks of denominators and paired omissions."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = os.environ.get("CORE_TEST_ARCHIVE")
MOVIES = os.environ.get("CORE_MOVIES_ARCHIVE")
HERE = Path(__file__).resolve().parent


def call(*args):
    return subprocess.run([sys.executable, "-B", "-S", str(HERE / "verify_derived.py"), *args],
                          capture_output=True, encoding="utf-8")


class Derived(unittest.TestCase):
    def test_incomplete_request_has_no_partial_report(self):
        for args in [("--archive", HERE), ("--only", "joint", "--movies", HERE),
                     ("--only", "support", "--archive", HERE)]:
            p = call(*args)
            self.assertEqual((p.returncode, p.stdout), (2, ""))
            self.assertIn("error:", p.stderr)
            self.assertNotIn("Traceback", p.stderr)

    def test_unavailable_reply_and_wrong_edits(self):
        from derived_joint import measure
        x = measure(["TK", "TR", "XM", "UK", "unusable"])
        self.assertEqual([x[k] for k in ("eligible", "usable", "title", "kept", "joint", "edits")],
                         [5, 4, 2, 2, 1, 5])
        self.assertEqual(x["bounds"], [0, 2])
        self.assertEqual(x["f1_terms"], [4, 10])

    def test_exclusion_unit(self):
        from derived_cells import describe
        rows = [(0, 1, "UR"), (0, 2, "UX"), (1, 1, "UR"), (1, 2, "XR")]
        result = describe(rows, 3)
        self.assertEqual(result["direct_U"]["n"], 3)
        self.assertEqual(result["omit_reply"]["R"], [1, 2])
        self.assertEqual(result["omit_entity"]["R"], [0, 2])

    def test_word_class_and_priority(self):
        from derived_support import classify
        vocab = ["wex", "wor", "wep"]
        self.assertEqual(classify("wxx roxd", "wor road", vocab)[0], "ambiguous")
        self.assertEqual(classify("wex roxd", "wex road", vocab)[0], "generic")
        self.assertEqual(classify("wxr roxd", "wor road", vocab)[:2], ("unique", True))
        self.assertEqual(classify("wxr 2x", "wor 23", vocab)[0], "digit")

    @unittest.skipUnless(ROOT and MOVIES, "requires both archives")
    def test_full_report(self):
        proc = call("--archive", ROOT, "--movies", MOVIES)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertEqual(set(report), {"support", "cells", "joint"})
        data = report["cells"]
        for ds, n in (("hospital", 208), ("beers", 112), ("movies", 317)):
            for cond in "OWS":
                row = data[ds][cond]["all"]
                self.assertEqual(sum(row["transitions"].values()), n)
        for ds, field, expected in [
                ("beers", "city", [104, 104, 0, 0, 45, -104, -98]),
                ("movies", "without_Id", [132, 17, 56, 59, 41, 34, 41]),
                ("movies", "credits", [121, 17, 56, 48, 41, 34, 41]),
                ("movies", "Name", [11, 0, 0, 11, 11, 0, 0]),
                ("movies", "Creator", [100, 9, 46, 45, 40, 32, 39]),
                ("movies", "Director", [21, 8, 10, 3, 16, 0, 4])]:
            row = data[ds]["W"][field]
            a = row["direct_U"]
            self.assertEqual([a[k] for k in ("n", "R", "X", "U", "groups")] +
                             row["omit_reply"]["X_minus_R"], expected)
        for ds, expected in (("beers", [[72, 0, 0]] * 3),
                             ("movies", [[41, 42, 21], [12, 45, 47], [11, 48, 45]])):
            common = data[ds]["common_U"]
            self.assertEqual([[common[c]["direct_U"][k] for k in "RXU"] for c in "OWS"], expected)
        s = report["support"]
        self.assertEqual(s["settings_checked"], 192)
        self.assertEqual(s["replies_checked"], 2304)
        self.assertEqual(s["word"]["errors"], dict(unique=95, ambiguous=11, generic=14, digit=97, space=2))
        self.assertEqual(s["word"]["unique"], dict(single=77, mixed=18, absent_token_single=57))
        self.assertEqual(s["word"]["repairs"]["openai_gpt-6.1-sol"]["unique"], 74)
        for ds, tag, n, h1, h3, groups in [
                ("hospital", "local_qwen2.5-14b", 24, 1, 0, 0),
                ("beers", "custom_z-ai_glm-5.3", 43, 6, 23, 3),
                ("beers", "custom_deepseek_deepseek-v4-pro", 48, 0, 9, 1)]:
            a = s[ds][tag]
            self.assertEqual((a["entities"], a["real|1|standard"]["hits"],
                              a["real|3|standard"]["hits"], a["real|3|standard"]["nonzero_groups"]),
                             (n, h1, h3, groups))
        j = report["joint"]
        d = j["DeepSeek-V4-Pro"]
        self.assertEqual(d["full"]["standard"]["f1_terms"], [104, 151])
        self.assertEqual(d["full"]["evidence"]["f1_terms"], [82, 119])
        self.assertEqual(d["full"]["net_bounds"], [6, 27])
        self.assertEqual(d["omit_one"]["f1_joint_disagreements"], [4, 5, 10, 12, 13, 16, 18, 19])
        self.assertEqual(d["omit_two"]["f1_signs"], [84, 0, 87])
        for tag, row in j.items():
            self.assertEqual(row["omit_one"]["joint_signs"], [19, 0, 0] if tag.startswith("GPT") else [0, 0, 19])
            self.assertEqual(row["omit_two"]["joint_signs"], [171, 0, 0] if tag.startswith("GPT") else [0, 0, 171])
        g = j["GLM-5.3"]["single_cases"]["5"]
        self.assertEqual([[g[p][k] for k in ("title", "joint")] for p in ("standard", "evidence")],
                         [[49, 18], [49, 49]])
