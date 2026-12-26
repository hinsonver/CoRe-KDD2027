"""Archive regression for the county exclusion analysis; no model execution."""
import os
from pathlib import Path
import unittest


@unittest.skipUnless(os.environ.get("CORE_TEST_ARCHIVE"), "historical archive not requested")
class HospitalCounty(unittest.TestCase):
    def test_saved_outputs(self):
        from verify_county import run
        report = run(Path(os.environ["CORE_TEST_ARCHIVE"]))
        direct = report["direct"]
        self.assertEqual(len(direct), 7)
        for key, results in direct.items():
            self.assertEqual(len(results), 8)
            for pair in results.values():
                self.assertEqual(pair["identity"]["full"]["errors"], 219)
                self.assertEqual(pair["identity"]["excluded"]["errors"], 216)
                self.assertEqual(pair["all"]["excluded"]["errors"], 506)
        gpt = direct["O"]["GPT-6.1-Sol"]["identity"]
        self.assertAlmostEqual(gpt["full"]["repair_f1"], 430/459)
        self.assertAlmostEqual(gpt["excluded"]["repair_f1"], 424/432)
        self.assertEqual(report["tabclean_O_W"]["full"], dict(both=346, lost=29, gained=23))
        self.assertEqual(report["tabclean_O_W"]["excluded"], dict(both=343, lost=29, gained=23))
        for aligned in report["aligned"].values():
            self.assertEqual(len(aligned), 4)
            for record in aligned.values():
                self.assertEqual(record["identity"]["full"]["errors"], 208)


if __name__ == "__main__":
    unittest.main()
