"""Offline Movies tests. The optional integration test requires an extracted archive."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

from score_movies import checked, mapped_targets, score_model

HERE = Path(__file__).resolve().parent
ARCHIVE = os.environ.get("CORE_MOVIES_ARCHIVE")


def cli(root):
    return subprocess.run([sys.executable, "-B", str(HERE / "score_movies.py"),
                           "--archive", str(root)], capture_output=True, text=True)


class MoviesCLI(unittest.TestCase):
    def test_missing_bundle_gives_no_report(self):
        result = cli(HERE / "example")
        self.assertEqual(result.returncode, 2)
        self.assertIn("BUNDLE.json", result.stderr)
        self.assertEqual(result.stdout, "")

    @unittest.skipUnless(ARCHIVE, "historical Movies archive not requested")
    def test_historical_counts(self):
        result = cli(ARCHIVE)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        expected = {
            "DeepSeek-V4-Pro": (52, 41, 10, 23, 7, 3, 16),
            "Qwen3.8-Max": (52, 50, 21, 46, 19, 2, 27),
            "GLM-5.3": (49, 52, 18, 52, 16, 2, 36),
            "GPT-6.1-Sol": (57, 26, 39, 26, 20, 19, 6),
        }
        self.assertEqual(report.keys(), expected.keys())
        for model, (ts, te, js, je, both, st, ev) in expected.items():
            bad = int(model == "GLM-5.3")
            self.assertEqual(report[model], dict(
                eligible=57, replies_per_prompt=19,
                standard=dict(title=ts, joint=js, unusable_replies=bad, affected_targets=3 * bad),
                evidence=dict(title=te, joint=je, unusable_replies=0, affected_targets=0),
                both=both, standard_only=st, evidence_only=ev))


class MoviesProtocol(unittest.TestCase):
    def setUp(self):
        self.blocks = [{2: ("Nola", "One, Two"), 4: ("Reno", "Three")}]
        self.screen = [dict(name="Nola", known="True"), dict(name="Reno", known="True")]
        self.replies = [dict(type="near", support="1", prompt=prompt, chunk=0,
                             output=json.dumps(dict(corrections=[])))
                        for prompt in ("standard", "evidence")]

    def evaluate(self):
        return score_model(self.blocks, self.screen, self.replies)

    def test_hash_mismatch(self):
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            checked(HERE / "LICENSE", "0" * 64)

    def test_title_and_normalized_director_on_same_row(self):
        self.replies[0]["output"] = json.dumps(dict(corrections=[
            dict(row=2, column="Name", value=" NOLA "),
            dict(row=2, column="Director", value="one ,Two"),
            dict(row=4, column="Name", value="Reno"),
            dict(row=4, column="Director", value="Third person")]))
        report = self.evaluate()
        self.assertEqual(report["standard"]["title"], 2)
        self.assertEqual(report["standard_only"], 1)
        self.assertEqual(report["evidence"]["unusable_replies"], 0)

    def test_invalid_output_does_not_remove_targets(self):
        self.replies[0]["output"] = '{"'
        self.screen[0]["known"] = "False"
        report = self.evaluate()
        self.assertEqual(report["eligible"], 1)
        self.assertEqual(report["standard"], dict(title=0, joint=0, unusable_replies=1,
                                                  affected_targets=1))

    def test_reject_missing_duplicate_or_invalid_screen(self):
        for screen in ([], self.screen[:1], self.screen * 2,
                       [self.screen[0], dict(name="Reno", known="yes")]):
            with self.assertRaises(ValueError):
                score_model(self.blocks, screen, self.replies)

    def test_reject_missing_or_duplicate_reply(self):
        for replies in (self.replies[:1], self.replies * 2):
            with self.assertRaises(ValueError):
                score_model(self.blocks, self.screen, replies)

    def test_reject_ambiguous_or_unmapped_edits(self):
        for rows in ([2, 2], [0], [21]):
            self.replies[0]["output"] = json.dumps(dict(corrections=[
                dict(row=i, column="Name", value="Nola") for i in rows]))
            with self.assertRaises(ValueError):
                self.evaluate()

    def test_validate_planned_fields_and_local_positions(self):
        table = [dict(Name="Nila", Director="One") for _ in range(20)]
        plan = dict(plan=[], chunk_rows={"1": [list(reversed(range(20)))]})
        for i in range(3):
            table[i]["Name"] += str(i)
            plan["plan"].append(dict(rows=[i], near=table[i]["Name"],
                                     facts=dict(Director="One"), famous=dict(name="Nola" + str(i))))
        self.assertEqual(mapped_targets(plan, table, table)[0][20], ("Nola0", "One"))
        with self.assertRaises(ValueError):
            mapped_targets(plan, table, [dict(Name="Nola0", Director="One")] + table[1:])
        plan["chunk_rows"]["1"] *= 2
        with self.assertRaises(ValueError):
            mapped_targets(plan, table, table)


if __name__ == "__main__":
    unittest.main()
