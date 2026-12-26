"""Cross-check all film-level decisions directly against the archived responses."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

import score_movies

ARCHIVE = os.environ.get("CORE_MOVIES_ARCHIVE")
HERE = Path(__file__).resolve().parent
EXPECTED = {
    # standard title/joint, evidence title/joint, shared, gained, lost, TR to TK
    "DeepSeek-V4-Pro": (52, 10, 41, 23, 7, 16, 3, 15),
    "Qwen3.8-Max": (52, 21, 50, 46, 19, 27, 2, 26),
    "GLM-5.3": (49, 18, 52, 52, 16, 36, 2, 31),
    "GPT-6.1-Sol": (57, 39, 26, 26, 20, 6, 19, 6),
}


def fold(s):
    return re.sub(r"\s*,\s*", ",", re.sub(r"\s+", " ", str(s).lower().strip()))


def direct(plan, replies, prompt):
    """Use the original plan and local row coordinates, not the scorer's files or parser."""
    states = {}
    by_position = {item["rows"][0]: item for item in plan["plan"]}
    for r in replies:
        if (r["type"], r["support"], r["prompt"]) != ("near", "1", prompt):
            continue
        raw = r["output"]
        try:
            edits = json.loads(raw[raw.index("{"):raw.rindex("}")+1])["corrections"]
        except (ValueError, KeyError):
            edits = None
        for j, i in enumerate(plan["chunk_rows"]["1"][r["chunk"]], 1):
            if i not in by_position:
                continue
            film = by_position[i]
            if not isinstance(edits, list):
                states[str(i)] = "unusable"
                continue
            proposed = {e["column"]: e["value"] for e in edits if e["row"] == j}
            name = fold(proposed.get("Name", film["near"]))
            original = fold(film["famous"]["name"])
            assigned = fold(film["facts"]["Director"])
            credit = fold(proposed.get("Director", assigned))
            matches = [fold(v) for v in film["famous"]["director"].split(",") if v.strip()]
            title = {original: "T", fold(film["near"]): "U"}.get(name, "X")
            director = "K" if credit == assigned else "M"
            if any(v in credit for v in matches):
                director = "R"
            states[str(i)] = title + director
    return states


@unittest.skipUnless(ARCHIVE, "supply CORE_MOVIES_ARCHIVE for the archived outputs")
class History(unittest.TestCase):
    def test_public_command(self):
        proc = subprocess.run([sys.executable, "-B", "-S", str(HERE / "verify_joint.py"),
                               "--archive", ARCHIVE], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        summaries = json.loads(proc.stdout)
        self.assertEqual(summaries.keys(), EXPECTED.keys())
        for name, expected in EXPECTED.items():
            row = summaries[name]
            self.assertEqual(tuple(row["table"] + [row["gained"], row["lost"],
                                                   row["gained_from_directed"]]), expected)

    def test_raw_coordinates_and_set_membership(self):
        import verify_joint
        root = Path(ARCHIVE)
        reports = verify_joint.run(root)
        plan = json.loads((root / "data/final/_near/movies/plan.json").read_bytes())
        for name, tag in score_movies.TAGS.items():
            replies = json.loads((root / f"artifacts/raw_outputs/near/{tag}__movies.json").read_bytes())
            x, y = [direct(plan, replies, p) for p in ("standard", "evidence")]
            self.assertEqual(len(x), 57)
            self.assertEqual(x.keys(), y.keys())
            report = reports[name]
            self.assertEqual(report["eligible"], 57)
            self.assertEqual(report["cohort"], "screened")
            self.assertEqual([r["states"] for r in report["outputs"]], [x, y])
            self.assertEqual(sum(s == "unusable" for s in x.values()), 3 if name == "GLM-5.3" else 0)
            self.assertNotIn("unusable", y.values())
            for group, pair in (("both", (True, True)), ("neither", (False, False)),
                                ("gained", (False, True)), ("lost", (True, False))):
                selected = sorted(i for i in x if (x[i] == "TK", y[i] == "TK") == pair)
                self.assertEqual(report["comparison"]["keys"][group], selected)
            selected = sorted(i for i in x if (x[i], y[i]) == ("TR", "TK"))
            self.assertEqual(report["comparison"]["gained_from_directed"], selected)
