"""Contracts for input-derived evidence, not for model behavior."""
import unittest

import evidence
from score import prepare
from strata import Rules, SOURCES


def sample(pairs, **options):
    dirty = [dict(row=str(i), **a) for i, (a, _) in enumerate(pairs)]
    gold = [dict(row=str(i), **b) for i, (_, b) in enumerate(pairs)]
    return prepare(dirty, gold, key="row", edits=options.pop("edits", []), **options)


def beer(city="New Town CA", state="", abv="0.05%"):
    return dict(city=city, state=state, abv=abv)


class StrataTests(unittest.TestCase):
    def check(self, rules, key, col, *expected):
        tags = list(rules.labels(str(key), col))
        self.assertCountEqual(tags, expected)
        for tag in tags:
            self.assertTrue(SOURCES[tag].strip())

    def test_options_and_columns(self):
        data = sample([(dict(Id="z"), dict(Id="a"))])
        for spec in (None, [], {"movie": True}, {"movies": 0}, {"hospital_s": "no"},
                     {"beers": None}, {"movies": True}, {"beers": True}, {"hospital_s": True},
                     {"unmapped_ids": "Id"}, {"unmapped_ids": ["row"]},
                     {"unmapped_ids": ["Id", "Id"]}, {"unmapped_ids": [[]]},
                     {"unmapped_ids": ["no"]}):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                Rules(data, spec)
        rules = Rules(data, dict(beers=False, hospital_s=False, movies=False))
        self.check(rules, 0, "Id")
        self.assertEqual(rules.candidates(), [])
        self.assertEqual(list(rules.location_rows()), [])
        self.check(Rules(data, dict(unmapped_ids=["Id"])), 0, "Id", "id:unmapped")

    def test_both_location_cells_must_match_the_split_rule(self):
        ref = beer("New Town", "CA", "0.05")
        pairs = [(d, ref) for d in (beer(), beer("New Town NY"), beer(state="CA"),
                                    beer("New Town"), beer(state="NY"), beer(), ref)]
        rules = Rules(sample(pairs, exclude=["5"]), dict(beers=True))
        self.assertEqual(list(rules.location_rows()), ["0"])
        for c in ("city", "state"):
            self.check(rules, 0, c, "beers:location")
            for i in range(1, len(pairs)):
                self.check(rules, i, c)

    def test_abv_conversion_is_not_a_change_to_string_scoring(self):
        pairs = [(beer(abv=a), beer(abv=b)) for a, b in (
            ("0.05%", "0.05"), ("0.052000000000000005%", "0.052"),
            ("0.053%", "0.052"), ("0.0520%", "0.0520"), ("0.050%", "0.05"),
            ("no%", "no"), ("1e999999999%", "1"), ("%", ""), ("0.051", "0.05"))]
        data = sample(pairs, edits=[["1", "abv", "0.052000000000000005"]])
        rules = Rules(data, dict(beers=True))
        self.check(rules, 0, "abv", "beers:abv_suffix", "beers:abv_compact")
        self.check(rules, 1, "abv", "beers:abv_compact")
        self.assertEqual(data.state("1", "abv"), "X")
        self.check(rules, 3, "abv", "beers:abv_suffix")
        self.check(rules, 4, "abv", "beers:abv_compact")
        for i in (2, 5, 6, 7, 8):
            self.check(rules, i, "abv")

    def test_years_preserve_input_order_without_reading_predictions_or_inserting_gold(self):
        pairs = [(dict(Year=d), dict(Year=g)) for d, g in (
            ("2002 2001 2003", "1999"), ("2004  2005 2006", "2005"),
            ("2004 2004 2005", "2004"), ("2001-2003", "2002"),
            ("2001 x 2003", "2002"), ("2001 2002 2003", "2001 2002 2003"),
            ("2001 2002 2003", "2003"), ("9"*5000 + " 2002 2003", "2003"))]
        for edits in ([], [["0", "Year", "1999"], ["1", "Year", "1999"]]):
            data = sample(pairs, edits=edits, exclude=["6"])
            rules = Rules(data, dict(movies=True))
            choices = rules.candidates()
            self.assertEqual(choices, [["0", "Year", ["2002", "2001", "2003"]],
                                       ["1", "Year", ["2004", "2005", "2006"]]])
            self.assertEqual(len(evidence.candidates(choices, data)), 2)
            for i in (0, 1):
                self.check(rules, i, "Year", "movies:year")
            for i in range(2, len(pairs)):
                self.check(rules, i, "Year")

    def test_movie_format_rules_require_both_the_pattern_and_reference_match(self):
        ref = dict(RatingCount="1234567", RatingValue="7", Id="gold")
        pairs = [(dict(RatingCount=c, RatingValue=v, Id="dirty"), ref)
                 for c, v in (("1,234,567", "7.0"), ("1,23,4567", "7.00"),
                              ("1,234,560", "8.0"))]
        data = sample(pairs)
        rules = Rules(data, dict(movies=True))
        self.check(rules, 0, "RatingCount", "movies:grouping")
        self.check(rules, 0, "RatingValue", "movies:dot_zero")
        self.check(rules, 0, "Id")
        for i in (1, 2):
            for c in ref:
                self.check(rules, i, c)

    def test_evaluator_syllables_describe_words_not_whole_cell_recovery(self):
        ref = dict(HospitalName="osklogar memorial hospital", City="bamor", Sample="123",
                   ProviderNumber="94701", Address1="2593 nybrin road")
        d = dict(HospitalName="oskxogar memoriax hospitax", City="baxor", Sample="12x",
                 ProviderNumber="9470x", Address1="2593xnybrinxroad")
        pairs = [(d, ref), (dict(d, HospitalName="oskxogar memorial hospital"), ref),
                 (dict(d, HospitalName="osklogar memoriax hospitax"), ref)]
        rules = Rules(sample(pairs), dict(hospital_s=True))
        for c, label in (("HospitalName", "unique_mixed"), ("City", "ambiguous"),
                         ("ProviderNumber", "digit"), ("Address1", "space")):
            self.check(rules, 0, c, "hospital_s:" + label)
        self.check(rules, 0, "Sample")
        self.check(rules, 1, "HospitalName", "hospital_s:unique_only")
        self.check(rules, 2, "HospitalName", "hospital_s:generic")

    def test_unsupported_hospital_spellings_are_unknown(self):
        pairs = [(dict(City=d), dict(City=g)) for d, g in
                 (("", "bamor"), ("bxzzz", "bazzz"), ("bzmar", "bamor"),
                  ("x"*10000, "a"*10000), ("bamor", "bamor"))]
        rules = Rules(sample(pairs), dict(hospital_s=True))
        for i in range(4):
            self.check(rules, i, "City", "hospital_s:unknown")
        self.check(rules, 4, "City")
