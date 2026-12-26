"""Optional evidence on scored errors. No rule consults a cleaner's output.

The reference determines error membership and whether a proposed local conversion
reaches the recorded target. It never supplies choices for a dirty year. Tags may
overlap; an unmatched rule is not evidence of impossibility.
"""
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
import re

from derived_support import classify
from score import _names


SOURCES = {
    "beers:location": "Dirty city is reference city + space + two-letter state; dirty state is empty",
    "beers:abv_suffix": "Removing % from the decimal string gives the exact reference string",
    "beers:abv_compact": "Strip %, round to three places (half even), trim trailing fractional zeros and dot; exact reference",
    "movies:grouping": "Removing valid thousands commas from RatingCount gives the exact reference",
    "movies:dot_zero": "Removing .0 from an integer-form RatingValue gives the exact reference",
    "movies:year": "Three distinct four-digit years separated by whitespace, in dirty input order",
    "id:unmapped": "Caller declares an identifier field without a supplied mapping; no inference from values",
    "hospital_s:unique_only": "Evaluator's 24 syllables give one spelling for the only damaged word",
    "hospital_s:unique_mixed": "Evaluator's 24 syllables give one synthetic spelling; English words also damaged",
    "hospital_s:ambiguous": "Evaluator's 24 syllables admit several synthetic spellings",
    "hospital_s:digit": "A numeric token is damaged (first priority among aligned Hospital S words)",
    "hospital_s:generic": "Only generic English terms are damaged under the Hospital S rule",
    "hospital_s:space": "Hospital S x-substitution changes the number of words; no word alignment",
    "hospital_s:unknown": "Missing or unsupported Hospital S spelling or substitution; no recovery inference",
}

# CoRe code/src/hospital_variants.py (SYL, surrogate_value). This is evaluator
# knowledge, not a list of choices shown to the cleaner. Validate the bounded S
# grammar before calling the historical wildcard enumerator on external text.
SYLLABLES = ("ba vel mor tas quen dri lo fen zar pim rho sul tor wex ny cal "
             "brin osk ula gar hep jou kel vas").split()
_SYL = "(?:" + "|".join(SYLLABLES) + ")"
_HOSPITAL = {
    "ProviderNumber": "[0-9]{5}",
    "ZipCode": "[0-9]{5}",
    "PhoneNumber": "[0-9]{10}",
    "HospitalName": _SYL + "{3} (?:medical center|regional hospital|memorial hospital|health center)",
    "Address1": "[0-9]{2,4} " + _SYL + "{2} (?:street|avenue|road|drive|blvd)",
    "City": _SYL + "{2,3}",
    "CountyName": _SYL + "{2,3}",
}
_MOVIES = {"Year", "RatingValue", "RatingCount"}
_BEERS = {"city", "state", "abv"}


def _spelling(col, dirty, gold):
    if len(dirty) != len(gold) or not re.fullmatch(_HOSPITAL[col], gold):
        return "unknown"
    # The generator substitutes x for one character, possibly at several positions.
    changes = {(d, g) for d, g in zip(dirty, gold) if d != g}
    if len(changes) != 1 or next(iter(changes))[0] != "x":
        return "unknown"
    kind, generic, _ = classify(dirty, gold, SYLLABLES)
    if kind == "unique":
        return "unique_mixed" if generic else "unique_only"
    return kind


def _abv(dirty, gold):
    if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?%", dirty):
        number = dirty[:-1]
        if number == gold:
            yield "beers:abv_suffix"
        # This describes a conversion, not a numeric tolerance in the scorer.
        with localcontext() as ctx:
            ctx.rounding = ROUND_HALF_EVEN
            compact = format(Decimal(number), ".3f").rstrip("0").rstrip(".")
        if compact == gold:
            yield "beers:abv_compact"


class Rules:
    """Build reusable cell labels from a Prepared table pair and explicit opt-ins."""

    def __init__(self, data, spec):
        flags = {"beers", "hospital_s", "movies"}
        if not isinstance(spec, dict) or spec.keys() - flags - {"unmapped_ids"}:
            raise ValueError("Expected a rules object with known options")
        if any(not isinstance(spec[f], bool) for f in flags & spec.keys()):
            raise ValueError("beers, hospital_s and movies must be booleans")
        ids = spec.get("unmapped_ids", [])
        if not isinstance(ids, list):
            raise ValueError("unmapped_ids must be a list of data columns")
        ids = _names(ids, data.columns, "unmapped ID column")
        if spec.get("beers") and not _BEERS <= data.columns:
            raise ValueError("beers requires city, state and abv")
        if spec.get("hospital_s") and not data.columns.intersection(_HOSPITAL):
            raise ValueError("hospital_s requires a Hospital identity column")
        if spec.get("movies") and not data.columns.intersection(_MOVIES):
            raise ValueError("movies requires Year, RatingCount or RatingValue")

        self._labels = {}
        self._locations = []
        self._years = {}
        for key in sorted(data.dirty.keys() - data.skip):
            dirty, gold = data.dirty[key], data.gold[key]
            if spec.get("beers"):
                if (dirty["state"] == "" and gold["city"].strip()
                        and re.fullmatch("[A-Za-z]{2}", gold["state"])
                        and dirty["city"] == gold["city"] + " " + gold["state"]):
                    self._locations.append(key)
                    for col in ("city", "state"):
                        self._add(key, col, "beers:location")
                for tag in _abv(dirty["abv"], gold["abv"]):
                    self._add(key, "abv", tag)
            if spec.get("hospital_s"):
                for col in data.columns.intersection(_HOSPITAL):
                    if dirty[col] != gold[col]:
                        self._add(key, col, "hospital_s:" + _spelling(col, dirty[col], gold[col]))
            if spec.get("movies"):
                self._movies(key, dirty, gold)
            for col in ids:
                if dirty[col] != gold[col]:
                    self._add(key, col, "id:unmapped")

    def _add(self, key, col, tag):
        self._labels.setdefault((key, col), []).append(tag)

    def _movies(self, key, dirty, gold):
        count = dirty.get("RatingCount", "")
        if re.fullmatch("[0-9]{1,3}(?:,[0-9]{3})+", count) and count.replace(",", "") == gold["RatingCount"]:
            self._add(key, "RatingCount", "movies:grouping")
        rating = dirty.get("RatingValue", "")
        if re.fullmatch(r"[0-9]+\.0", rating) and rating[:-2] == gold["RatingValue"]:
            self._add(key, "RatingValue", "movies:dot_zero")
        if dirty.get("Year") != gold.get("Year"):
            choices = dirty["Year"].split(maxsplit=3)
            if (len(choices) == len(set(choices)) == 3
                    and all(re.fullmatch("[0-9]{4}", v) for v in choices)):
                self._years[key] = choices
                self._add(key, "Year", "movies:year")

    def labels(self, row_key, col):
        return tuple(self._labels.get((row_key, col), ()))

    def candidates(self):
        return [[key, "Year", list(years)] for key, years in self._years.items()]

    def location_rows(self):
        return tuple(self._locations)
