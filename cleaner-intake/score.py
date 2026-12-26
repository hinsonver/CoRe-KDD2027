#!/usr/bin/env python3
"""Score a cleaner's saved edit list or complete repaired table, offline."""
import argparse
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import csv
import json
from pathlib import Path
import re


def norm(value):
    """CoRe value-equivalence rule (from the original pure probe_clean.norm)."""
    return re.sub(r"\s*,\s*", ",", " ".join(str(value).lower().split()))


def read_csv(path):
    """Read UTF-8 CSV as strings; preserve blanks and whitespace in cell values."""
    with Path(path).open(encoding="utf-8-sig", newline="") as src:
        reader = csv.reader(src, strict=True)
        try:
            header = next(reader, [])
            if not header or any(not c.strip() for c in header) or len(header) != len(set(header)):
                raise ValueError("CSV needs unique, nonempty column names")
            rows = []
            for values in reader:
                if len(values) != len(header):
                    raise ValueError(f"CSV width mismatch at line {reader.line_num}")
                rows.append(dict(zip(header, values)))
            if not rows:
                raise ValueError("CSV contains no data rows")
            return rows
        except csv.Error as exc:
            raise ValueError(f"Invalid CSV at line {reader.line_num}: {exc}") from exc


def _items(values, label):
    if not isinstance(values, Iterable) or isinstance(values, (str, bytes, Mapping)):
        raise ValueError(f"{label} must be a collection")
    return values


def _index(rows, key, label, expected=None):
    records = {}
    schema = expected
    for i, row in enumerate(_items(rows, label), 1):
        if not isinstance(row, Mapping):
            raise ValueError(f"{label} row {i}: expected a mapping")
        if schema is None:
            schema = set(row)
            if key not in schema or len(schema) < 2 or not all(isinstance(c, str) and c.strip() for c in schema):
                raise ValueError("Dirty table needs a key and at least one named data column")
        if row.keys() != schema or not all(isinstance(v, str) for v in row.values()):
            raise ValueError(f"{label} row {i}: schema mismatch or non-string cell")
        uid = row[key]
        if not uid.strip() or uid in records:
            raise ValueError(f"{label} row {i}: empty or duplicate key")
        records[uid] = row
    if not records:
        raise ValueError(f"{label} contains no data rows")
    return records, schema


def _names(values, allowed, label):
    names = list(_items(values, label))
    if not all(isinstance(v, str) and v in allowed for v in names):
        raise ValueError(f"Unknown or invalid {label}")
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate {label}")
    return set(names)


def _predictions(dirty, columns, edits, repaired, key, schema):
    """Prepare predictions from the dirty input and saved output, without gold access."""
    if repaired is not None:
        output, _ = _index(repaired, key, "Repaired", schema)
        if output.keys() != dirty.keys():
            raise ValueError("Repaired row keys differ from dirty row keys")
        edits = ((uid, c, row[c]) for uid, row in output.items() for c in columns)
    pred = {}
    for position, edit in enumerate(_items(edits, "Edits"), 1):
        if not isinstance(edit, (tuple, list)) or len(edit) != 3:
            raise ValueError(f"Edit {position}: expected [row key, column, value]")
        uid, c, value = edit
        if not all(isinstance(v, str) for v in edit) or uid not in dirty or c not in columns:
            raise ValueError(f"Edit {position}: invalid key, column or value")
        value = norm(value)
        if value != norm(dirty[uid][c]):
            pred[uid, c] = value
    return pred


@dataclass
class Prepared:
    dirty: dict
    gold: dict
    columns: set
    identity: set
    skip: set
    pred: dict

    def state(self, uid, column):
        """U/X/R on errors; K/M on initially valid cells."""
        value = self.pred.get((uid, column))
        target = self.gold[uid][column]
        if self.dirty[uid][column] == target:
            return "K" if value is None else "M"
        if value is None:
            return "U"
        return "R" if value == norm(target) else "X"


def input_digest(data, key):
    """Bind a scoring policy to both input tables, independently of CSV ordering."""
    from hashlib import sha256
    payload = json.dumps([key, data.dirty, data.gold], sort_keys=True,
                         separators=(",", ":"), ensure_ascii=False, default=dict)
    return sha256(payload.encode("utf-8")).hexdigest()


def fingerprint(dirty, reference, *, key):
    return input_digest(prepare(dirty, reference, key=key, edits=[]), key)


def score(dirty, reference, *, key, edits=None, repaired=None, identity=(), exclude=(),
          diagnostics=None):
    """Evaluate cell edits using a stable, unscored string key (not a row offset).

    Tables are nonempty iterables of string-to-string row mappings. All three
    tables must have the same columns and keys; row and column order may differ.
    Provide exactly one of repaired (entire table) or edits (ordered triples of
    [key value, data column, new string]). No-op edits are ignored; the last
    non-no-op on a cell wins. An empty edit list is a valid abstaining output.
    identity lists data columns; exclude lists keys to omit from all counts.
    Both the reference and any repaired table must include even excluded rows.

    errors (E) compares raw strings. predicted (P) counts changed cells after
    normalization; detected (D) counts predictions on errors; repaired (R)
    counts detections matching the normalized reference. mis_edits = P - D.
    The F1 fields are 2R/(E+P) and 2D/(E+P), or zero on a zero denominator.
    """
    data = prepare(dirty, reference, key=key, edits=edits, repaired=repaired,
                   identity=identity, exclude=exclude)
    if diagnostics is None:
        return metrics(data)
    from views import single
    return single(data, key, diagnostics)


def prepare(dirty, reference, *, key, edits=None, repaired=None, identity=(), exclude=()):
    """Validate and index once for scoring or paired diagnostics."""
    if (edits is None) == (repaired is None):
        raise ValueError("Supply exactly one of edits or repaired")
    if not isinstance(key, str) or not key.strip():
        raise ValueError("A nonempty string key column is required")
    dirty, schema = _index(dirty, key, "Dirty")
    columns = schema - {key}
    identity = _names(identity, columns, "identity column")
    skip = _names(exclude, dirty, "excluded key")
    pred = _predictions(dirty, columns, edits, repaired, key, schema)
    gold, _ = _index(reference, key, "Reference", schema)
    if gold.keys() != dirty.keys():
        raise ValueError("Reference row keys differ from dirty row keys")
    return Prepared(dirty, gold, columns, identity, skip, pred)


def metrics(data, omitted=frozenset()):
    groups = {g: dict(errors=0, predicted=0, detected=0, repaired=0)
              for g in ("all", "identity", "other")}
    for uid in data.dirty:
        if uid in data.skip:
            continue
        for c in data.columns:
            if (uid, c) in omitted:
                continue
            state = data.state(uid, c)
            for g in ("all", "identity" if c in data.identity else "other"):
                counts = groups[g]
                counts["errors"] += state in "UXR"
                counts["predicted"] += state in "XRM"
                counts["detected"] += state in "XR"
                counts["repaired"] += state == "R"
    for counts in groups.values():
        denom = counts["predicted"] + counts["errors"]
        counts["mis_edits"] = counts["predicted"] - counts["detected"]
        counts["repair_f1"] = 2 * counts["repaired"] / denom if denom else 0.0
        counts["detect_f1"] = 2 * counts["detected"] / denom if denom else 0.0
    return {"scored_rows": len(data.dirty) - len(data.skip), "excluded_rows": len(data.skip), **groups}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dirty", required=True, help="dirty CSV")
    parser.add_argument("--reference", required=True, help="reference CSV for evaluation only")
    parser.add_argument("--key", required=True, help="unchanging unique string key column")
    parser.add_argument("--diagnostics", type=Path, help="view configuration JSON")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--fingerprint", action="store_true", help="print the input binding and exit")
    inputs.add_argument("--edits", help="JSON array of [row key, column, value] triples")
    inputs.add_argument("--repaired", help="full repaired CSV with the same keys and columns")
    parser.add_argument("--identity", action="append", default=[], help="identity column (repeatable)")
    parser.add_argument("--exclude", action="append", default=[], help="excluded key value (repeatable)")
    args = parser.parse_args(argv)
    try:
        if args.fingerprint:
            if args.diagnostics or args.exclude or args.identity:
                raise ValueError("Use --fingerprint with only dirty, reference and key")
            print(fingerprint(read_csv(args.dirty), read_csv(args.reference), key=args.key))
            return
        payload = ({"edits": json.loads(Path(args.edits).read_text(encoding="utf-8"))}
                   if args.edits is not None else {"repaired": read_csv(args.repaired)})
        if args.diagnostics:
            from pair import _json
            config = _json(args.diagnostics)
            if not isinstance(config, dict):
                raise ValueError("Expected a diagnostics object")
            payload["diagnostics"] = config
        result = score(read_csv(args.dirty), read_csv(args.reference), key=args.key,
                       identity=args.identity, exclude=args.exclude, **payload)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
