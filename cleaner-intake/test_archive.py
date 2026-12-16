"""Optional integration test: point CORE_TEST_ARCHIVE at an already acquired checkout."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

HERE=Path(__file__).resolve().parent
@unittest.skipUnless(os.environ.get("CORE_TEST_ARCHIVE"), "historical archive not requested")
class ArchivedHospital(unittest.TestCase):
    def test_paired_replay(self):
        proc = subprocess.run([sys.executable,"-B",str(HERE/"verify_hospital.py"),
                               "--archive",os.environ["CORE_TEST_ARCHIVE"],"--paired"],
                              capture_output=True,text=True)
        self.assertEqual(proc.returncode,0,proc.stderr)
        result = json.loads(proc.stdout)
        for method in ("program","direct"):
            for name in ("O-W","O-S","W-S"):
                report = result["pairs"][method][name]
                for side, label in zip(("left","right"),name.split("-")):
                    self.assertEqual(report[side]["scores"],result["conditions"][label][method])
                t = report["all"]
                self.assertEqual(t["both_repaired"]+t["lost"],report["left"]["scores"]["all"]["repaired"])
                self.assertEqual(t["both_repaired"]+t["gained"],report["right"]["scores"]["all"]["repaired"])
        w = result["pairs"]["program"]["O-W"]
        self.assertEqual([w["all"][k] for k in ("both_repaired","lost","gained")],[346,29,23])
        self.assertEqual(w["all"]["errors_by_transition"]["UU"],25)
        self.assertEqual(w["all"]["errors_by_transition"]["RX"],13)
        self.assertEqual(w["right"]["scores"]["all"]["mis_edits"],0)
        self.assertEqual(w["right"]["coverage"],dict(present=295, absent=97, target_key=24,
                                                       damaged_key=7, missing_key=0))
        self.assertEqual(w["right"]["screen"]["conflict"],15)
        self.assertEqual(w["right"]["screen"]["agree"],227)
        self.assertEqual(result["pairs"]["direct"]["O-W"]["right"]["visible_groups"],50)

    def test_two_real_outputs_three_conditions(self):
        p=subprocess.run([sys.executable,"-B",str(HERE/"verify_hospital.py"),"--archive",os.environ["CORE_TEST_ARCHIVE"]],capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stderr)
        report=json.loads(p.stdout)
        for cond, expected in {"O":(464,375),"W":(374,369),"S":(298,386)}.items():
            a,b=(report["conditions"][cond][k] for k in ("direct","program"))
            self.assertEqual((a["all"]["repaired"],b["all"]["repaired"]),expected)
            self.assertEqual((a["scored_rows"],b["scored_rows"]),(1000,850))
        self.assertEqual(report["chunk_groups_checked"],450)
        self.assertTrue(report["paired_rows_and_chunks"])

if __name__=="__main__": unittest.main()
