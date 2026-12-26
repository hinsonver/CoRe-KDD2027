"""Checks for the paired inputs and saved repair counts in Report §6.4."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest


SCRIPT = Path(__file__).with_name("verify_controls.py")
ARCHIVE = os.environ.get("CORE_TEST_ARCHIVE")
MOVIES = os.environ.get("CORE_MOVIES_ARCHIVE")


class ControlReplay(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, "-B", str(SCRIPT), "--archive", *args],
                              capture_output=True, text=True)

    def test_missing_manifest(self):
        result = self.run_cli(str(SCRIPT.parent / "example"))
        self.assertEqual(result.returncode, 2)
        self.assertIn("MANIFEST.sha256", result.stderr)
        self.assertEqual(result.stdout, "")

    @unittest.skipUnless(ARCHIVE, "archived experiments not supplied")
    def test_paired_evidence(self):
        result = self.run_cli(ARCHIVE)
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        for i, c in enumerate("OWS"):
            rec = data["aligned"][c]
            self.assertEqual(rec["same_provider"], [79, 79])
            self.assertEqual(rec["other_providers"], [(98, 69, 60)[i], 102])
            self.assertEqual(rec["provider_number"], [(24, 11, 15)[i], 27])
            self.assertEqual(rec["edits"], (208, 208, 204)[i])
            self.assertEqual(rec["city_errors"], 33)
            self.assertEqual(rec["city_elsewhere"], 33)
            self.assertEqual(rec["city_in_name"], (9, 0, 0)[i])
            self.assertEqual(data["beers_city_state"][c], 127)
            for ds, scores in (("hospital", (.476, .592, .554)), ("beers", (.948, .744, .987))):
                self.assertEqual(round(data["raha_baran"][ds][c]["mean_f1"], 3), scores[i])
        self.assertNotIn("movies", data["raha_baran"])
        w = data["raha_baran"]["beers"]["W"]
        self.assertEqual([round(s, 3) for s in w["f1"]], [.996, .252, .984])
        self.assertEqual(w["counts"][1], [127, 119, 31, 119])

    @unittest.skipUnless(ARCHIVE and MOVIES, "both archives required")
    def test_movies(self):
        result = self.run_cli(ARCHIVE, "--movies", MOVIES)
        self.assertEqual(result.returncode, 0, result.stderr)
        records = json.loads(result.stdout)["raha_baran"]["movies"]
        self.assertEqual([round(records[c]["mean_f1"], 3) for c in "OWS"], [.220, .224, .224])
