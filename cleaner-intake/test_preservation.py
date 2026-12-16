import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parent

class CityExample(unittest.TestCase):
    def run_case(self, edits, known, targets=None):
        targets = targets or [
            {"row":"a","entity":"e1","assigned":"Elm","fact":"St Mark"},
            {"row":"b","entity":"e2","assigned":"Fir","fact":"Oak"},
            {"row":"c","entity":"e3","assigned":"Pine","fact":"Bay"}]
        with TemporaryDirectory() as tmp:
            from pathlib import Path
            tmp = Path(tmp)
            for name, v in [("targets",targets),("known",known),("edits",edits)]:
                if v is not None:
                    (tmp/name).write_text(json.dumps(v))
            cmd=[sys.executable, str(ROOT/"score_city.py"), "--targets",str(tmp/"targets"),
                 "--known",str(tmp/"known"),"--edits",str(tmp/"edits")]
            return subprocess.run(cmd,capture_output=True,text=True)

    def test_denominator_includes_known_entity_without_an_edit(self):
        r=self.run_case([{"row":"a","column":"City","value":"Saint Mark"},
                         {"row":"c","column":"City","value":"Bay"}],["e1","e2"])
        self.assertEqual(r.returncode,0,r.stderr)
        self.assertEqual(json.loads(r.stdout),{"known":2,"directed_rewrites":1,"other_city_edits":0,"rate":0.5})

    def test_unrelated_or_replaced_edit_is_not_a_directed_rewrite(self):
        r=self.run_case([{"row":"a","column":"City","value":"Saint Mark"},
                         {"row":"a","column":"City","value":"Elm"},
                         {"row":"b","column":"City","value":"Birch"}],["e1","e2"])
        self.assertEqual(r.returncode,0,r.stderr)
        self.assertEqual(json.loads(r.stdout),{"known":2,"directed_rewrites":0,"other_city_edits":1,"rate":0})

    def test_missing_empty_or_unmapped_screen_is_an_error(self):
        for known in (None,[],["e1","missing"],["e1","e1"]):
            with self.subTest(known=known):
                self.assertNotEqual(self.run_case([],known).returncode,0)

if __name__=="__main__":
    unittest.main()
