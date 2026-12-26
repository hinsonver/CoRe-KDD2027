"""New cleaner contracts: no model calls. Fixtures exercise cell masks and support."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import unittest

import pair
import score

HERE = Path(__file__).parent


class EvidenceViews(unittest.TestCase):
    def setUp(self):
        self.d = [dict(id="a", p="P", city="X", n="0"),
                  dict(id="b", p="P", city="Y", n="2"),
                  dict(id="c", p="P", city="Y", n="3")]
        self.g = copy.deepcopy(self.d)
        self.g[0].update(city="Y", n="1")
        self.edits = [["a","city","Y"], ["a","n","9"], ["b","city","X"]]
        self.side = dict(dirty=self.d, reference=self.g, key="id", edits=self.edits,
                         identity=["city"], condition="O", kind="original",
                         cleaner="rule", cohort="test", information="all")
        self.opts = dict(entity="p",visible="test",condition="O",
                         candidates=[["a","city",["Y","Z"]]])

    def run_score(self, opts, **more):
        args = dict(key="id", identity=["city"], edits=self.edits)
        args.update(more)
        return score.score(self.d, self.g, diagnostics=opts, **args)

    def mask(self, cells, condition="O"):
        return dict(condition=condition, cells=cells,
                    fingerprint=score.fingerprint(self.d,self.g,key="id"))

    def test_immutable_mapping_inputs(self):
        from types import MappingProxyType
        d = [MappingProxyType(row) for row in reversed(self.d)]
        g = [MappingProxyType(row) for row in self.g]
        guid = score.fingerprint(self.d,self.g,key="id")
        self.assertEqual(score.fingerprint(d,g,key="id"),guid)
        opts = dict(self.opts,mask=self.mask([["a","city"]]))
        got = score.score(d,g,key="id",identity=["city"],edits=self.edits,diagnostics=opts)
        self.assertEqual(got,self.run_score(opts))

    def test_entry(self):
        import inspect
        self.assertIn("diagnostics", inspect.signature(score.score).parameters)
        self.assertTrue(hasattr(score, 'fingerprint'))

    def test_tag_invariance_overlap_and_visibility(self):
        full = self.run_score(self.opts)
        info = full["diagnostics"]
        self.assertEqual(info["by_tag"]["peer:present"]["R"],1)
        self.assertEqual(info["by_tag"]["candidate:in"]["R"],1)
        self.assertEqual(info["by_tag"]["peer:absent"]["X"],1)
        self.assertEqual(info["valid_edits"],1)
        cells = self.run_score(self.opts,edits=[])["diagnostics"]["cells"]
        self.assertEqual([x["tags"] for x in cells],[x["tags"] for x in info["cells"]])
        self.assertEqual(len(cells),2)
        blocked=self.run_score(dict(self.opts,visible=[["a"],["b","c"]]))
        self.assertEqual(blocked["diagnostics"]["by_tag"]["peer:absent"]["errors"],2)

    def test_mask_excludes_only_scores_not_peers_or_other_columns(self):
        m=self.mask([["a","n"],["b","city"],["c","n"]])
        x=self.run_score(dict(self.opts,mask=m),exclude=["c"])
        self.assertEqual(x["all"]["predicted"],3)
        z=x["filtered"]
        self.assertEqual(z["all"]["errors"],1)
        self.assertEqual(z["all"]["repair_f1"],1)
        self.assertEqual(z["diagnostics"]["by_tag"]["peer:present"]["R"],1)
        self.assertEqual(z["diagnostics"]["valid_edits"],0)
        self.assertEqual(z["diagnostics"]["removed_cells"],2)
        self.assertEqual(z["scored_rows"],2)
        fixed=copy.deepcopy(self.d)
        fixed[0].update(city="Y",n="9")
        fixed[1].update(city="X")
        self.d.reverse()
        self.assertEqual(x,self.run_score(dict(self.opts,mask=m),exclude=["c"],edits=None,repaired=fixed))

    def test_mask_rejections(self):
        m=self.mask([["a","city"]])
        for bad in (dict(m,condition="W"),dict(m,fingerprint="wrong"),
                    dict(m,cells=[["a","id"]]),dict(m,cells=m["cells"]*2),
                    dict(m,cells=[["not here","city"]]),dict(m,cells=[]),"hospital_county"):
            with self.assertRaises(ValueError):
                self.run_score(dict(self.opts,mask=bad))
        self.d[2]["city"]="x"
        with self.assertRaises(ValueError):
            self.run_score(dict(self.opts,mask=m))

    def test_paired_mask_alignment(self):
        a=dict(self.side,diagnostics={**self.opts,"mask":self.mask([["a","n"]])})
        b=dict(self.side,condition="W",kind="surrogate",edits=[],
               diagnostics=dict(self.opts,condition="W",mask=self.mask([["a","n"]],"W")))
        def compare():
            return pair.compare(a,b,rows="same",columns="same",vary=[])
        r=compare()
        self.assertEqual(r["all"]["errors"],2)
        f=r["filtered"]
        self.assertEqual(f["all"]["errors"],1)
        self.assertEqual(f["fields"]["n"]["errors"],0)
        self.assertEqual(f["all"]["lost"],1)
        self.assertEqual(f["right"]["diagnostics"]["by_tag"]["peer:present"]["lost"],1)
        self.assertEqual(f["left"]["coverage"]["present"],1)
        self.assertEqual(f["left"]["coverage"]["absent"],0)
        self.assertEqual(len(f["cells"]),2)
        self.assertEqual(f["left"]["scores"]["all"]["mis_edits"],1)
        b["diagnostics"]["mask"]=self.mask([["b","n"]],"W")
        with self.assertRaises(ValueError):
            compare()
        del b["diagnostics"]["mask"]
        with self.assertRaises(ValueError):
            compare()

    def test_hospital_spelling_does_not_transfer_to_other_conditions(self):
        d = [{"key":"1","City":"baxor"}]
        g = [{"key":"1","City":"bamor"}]
        for c in ("O","W","F","S","S1"):
            with self.assertRaises(ValueError):
                score.score(d,g,key="key",edits=[],diagnostics=dict(condition=c,rules={"hospital_s":True}))

    def test_mapped_mask_still_checks_input(self):
        rows = {x:x.upper() for x in "abc"}
        cols = {"p":"provider","city":"town","n":"size"}
        def remap(data):
            return [dict(record=rows[r["id"]],**{v:r[k] for k,v in cols.items()}) for r in reversed(data)]
        dirty, gold = remap(self.d),remap(self.g)
        left = dict(self.side,diagnostics=dict(mask=self.mask([["a","city"]])))
        right = dict(self.side,condition="W",kind="surrogate",key="record",edits=[],
                     dirty=dirty,reference=gold,identity=["town"])
        def compare():
            right["diagnostics"]=dict(mask=dict(condition="W",cells=[["A","town"]],
                                               fingerprint=score.fingerprint(dirty,gold,key="record")))
            return pair.compare(left,right,rows=rows,columns=cols,vary=[])
        self.assertEqual(compare()["filtered"]["identity"]["errors"],0)
        gold[-1]["town"]="Z"
        with self.assertRaises(ValueError):
            compare()

    def test_split_requires_both_targets(self):
        d = [dict(id="r",city="New Town OH",state="",abv="0.05%")]
        g = [dict(id="r",city="New Town",state="OH",abv="0.05")]
        mask = dict(condition="O",fingerprint=score.fingerprint(d,g,key="id"),cells=[["r","state"]])
        out = score.score(d,g,key="id",edits=[["r","city","New Town"]],
                          diagnostics=dict(condition="O",rules={"beers":True},mask=mask))
        self.assertEqual(out["diagnostics"]["city_state"],dict(rows=1,city=1,state=0,both=0))
        self.assertEqual(out["filtered"]["diagnostics"]["city_state"]["rows"],0)
        self.assertEqual(out["filtered"]["diagnostics"]["by_tag"]["beers:location"]["R"],1)

    def test_fresh_seed_aliases_are_never_paired(self):
        for name in ("F", "F0", "f1", " F2 ", "fresh"):
            other = dict(self.side,condition=name,kind="surrogate")
            with self.subTest(condition=name), self.assertRaises(ValueError):
                pair.compare(self.side,other,rows="same",columns="same",vary=[])

    def test_pair_example(self):
        out=pair.from_file(HERE/"example/pair-views.json")
        self.assertEqual(out["all"]["gained"],1)
        self.assertEqual(out["filtered"]["all"]["gained"],0)
        self.assertEqual(out["filtered"]["right"]["diagnostics"]["by_tag"]["candidate:in"]["lost"],1)

    def test_cli(self):
        cmd=[sys.executable,"-B",str(HERE/"score.py"),"--dirty","example/dirty.csv",
             "--reference","example/reference.csv","--key","row_id","--edits","example/edits.json",
             "--diagnostics","example/views.json"]
        p=subprocess.run(cmd,cwd=HERE,capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stderr)
        a=json.loads(p.stdout)
        self.assertEqual(a["all"]["errors"],3)
        self.assertEqual(a["filtered"]["all"]["errors"],2)
