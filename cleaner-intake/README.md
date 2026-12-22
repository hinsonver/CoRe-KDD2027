# Score a saved cleaner output

Use `score.py` to score a **new saved output**, not to generate predictions. It accepts either a keyed edit list or a complete repaired table. Python 3.9+; standard library only. No configuration, credentials, downloaded data or network connection is needed for the example. Run the commands below from this directory.

## Try both input formats

```sh
python3 -B score.py --dirty example/dirty.csv --reference example/reference.csv --key row_id --identity facility --edits example/edits.json
python3 -B score.py --dirty example/dirty.csv --reference example/reference.csv --key row_id --identity facility --repaired example/repaired.csv
```

Both commands return the same result. For all four rows there are 3 errors, 3 effective edits, 2 edits on erroneous cells, 1 correct repair and 1 edit on an originally correct cell. Detection F1 is 2/3; repair F1 is 1/3. One typo is fixed, one receives a wrong replacement, one is left alone; an additional edit damages a valid city. Changing only the case of *Bay* does not count. The repaired CSV deliberately reverses the rows.

Supply the following for each condition:

- UTF-8 dirty and reference CSVs with the same uniquely named columns and the same nonempty, unique string row keys. Keys identify records, not entities that can recur. If your tables have no stable key, assign one **before** running the cleaner and carry it through to its output. The key is not scored. Do not align by row position after the cleaner has run.
- Exactly one prediction source: an ordered JSON list of `[row_key, column_name, new_string]` triples, or a complete repaired CSV with the same schema and keys. An empty list is a valid no-edit submission. An absent file, missing rows in a repaired table, or unknown keys in an edit list are errors, not abstentions.
- Name identity columns with repeated `--identity` flags, and any out-of-scope row keys with repeated `--exclude` flags. Keep these rows in the supplied tables: exclusions affect scoring, not alignment. With no identity columns specified, use the all-column result; the identity group is empty. The input contract does not infer identity fields, test splits, candidate sets or factual screens. Keep condition names, row mappings, exclusions and what the cleaner could see with the results.

The predictions are prepared from the dirty table and saved output, without using reference values. E (errors) compares original dirty and reference strings exactly. P (predicted) counts distinct effective edits after case and whitespace normalization, including spaces around commas. Within a cell the last non-no-op edit wins; a later no-op does not cancel it. D (detected) counts edited errors; R (repaired) counts those edits that match the normalized reference. P−D is the number of originally correct cells edited; D−R is the number of edited errors still not repaired. The F1s are 2D/(E+P) and 2R/(E+P), both zero if E+P is zero. This endpoint does not score year-candidate choices, estimate uncertainty, or construct new benchmark conditions.

## Compare the same errors across two conditions

```sh
python3 -B pair.py example/pair.json
```

The example compares an edit list with a reordered table. Both recover **one of three errors**, but not the same one. At row `a` the correct facility repair becomes a wrong replacement; at `b` the reverse happens. The error on `c` stays untouched. The unnecessary edit to the valid city of `a` disappears. Look at `all.lost` (1), `all.gained` (1), `all.both_repaired` (0) and `fields.city.valid_by_transition.MK` (1). No API, dependencies or archive are needed.

### Use your own outputs

Start from [pair.json](example/pair.json). Paths inside the file are relative to its directory. Add `--report report.json` to write a **new** file instead of stdout. An invalid pair exits with status 2 and no report. Use UTF-8 CSV and JSON. To call from Python, put this directory on the import path. `pair.from_file(path)` reads a config. `pair.compare(left, right, rows="same", columns="same", vary=["facility"])` accepts in-memory tables (lists of string dictionaries) and prediction triples instead of paths.

1. Give each side a distinct `condition` label and a `kind` of `original` or `surrogate`. Both sides must name the same `cleaner`, `cohort` (paired record set) and `information` (input and supervision policy). These are your declarations, not facts inferred from file names. Fresh or resampled records are not paired even if their row numbers happen to match. Keep the source alignment from construction: software cannot authenticate the meaning of arbitrary keys.
2. Supply `dirty`, `reference`, `key` and exactly one of `edits` or `repaired` per side, as above. Use optional `identity` and `exclude` arrays for identity columns and excluded keys. Both sides must agree after alignment. The evaluated population must be nonempty.
3. Set `rows` and `columns` to `"same"` for matching strings, or give complete left-to-right JSON maps, e.g. `{"a":"r1","b":"r2"}` for two rows. Include excluded rows; omit the unscored key from the column map. Keys and maps must be unique. Set `vary` to the left-side columns whose input or reference values may change. Use `[]` for identical inputs. A changed invariant value or a different set of erroneous cells, even with equal counts, stops the comparison. Never loosen these checks to pair fresh rows.

### Read the report

- `left.scores` and `right.scores` use the single-output definitions. The summaries under `all`, `identity`, `other` and `fields` (left column names) contain two complete transition matrices, with the left state first. On **errors**, U means no effective edit, X a wrong replacement and R a repair. Losses are RU + RX, gains UR + XR, common repairs RR. On **valid cells**, K means kept and M means edited. These are disjoint populations: X is never M. An unchanged error alone does not reveal what the cleaner detected internally.
- `cells` retains each error and each valid cell edited on either side, with both keys, column names, states, identity group and whether the dirty or reference string changed. Valid KK cells are counted but omitted from the list. Reports omit cell contents, but row keys and column names may still be sensitive.

### Optional evidence

- To check repeated values, provide `"entity":"provider"` and `"visible":"test"` **on both sides** if all scored rows can be inspected together. For chunks, replace `"test"` with an explicit partition such as `[["a","c"],["b","d"]]`. Every scored key must occur exactly once. Partitions must match after mapping. Do not specify visibility if it is unknown or varies by cell. The check omits all excluded rows, including any labeled development examples.
- `coverage` counts **errors**. Join other visible dirty rows on the exact raw entity key, never the reference key. In the same column, count normalized matches to the target reference, excluding the target row. A zero count means absent in that group only. Entity-key errors, damaged keys on the same row and blank keys are separate categories. `screen` counts **edits**: compare each replacement with a strict majority of the other rows' dirty values. The screen deliberately uses even a damaged nonblank raw key; consult the per-cell support flag before interpreting it. No peer, no majority, missing key and key edits are separate from agreement or conflict. A conflict is a reason to inspect the field, not a prescription to overwrite it.
- For ordered choices, add e.g. `"candidates":[["a","facility",["Clinic","Clerk"]]]` to a side. Supply only lists actually available at scored errors. Values must be distinct under normalization. The report gives the 1-based selected position, `"outside"` or `"unchanged"`, and whether the reference occurs in that list. A paired `same_candidates` flag compares the two ordered normalized lists when both were provided. No list means no choice interpretation. These diagnostics do not measure causal effects or compute significance tests.

## A separate check: preserving an assigned city

```sh
python3 -B score_city.py --targets example/city-targets.json --known example/city-known.json --edits example/city-edits.json
```

Expected: 2 known entities, 1 directed rewrite, 0 other city edits, rate 0.5. The two intended targets are the ones on the explicit screen. One has no edit; it stays in the denominator. A third entity is edited but is not known and does not enter the rate. Omitting the screen is an error. This small example accepts target rows only and one city assignment per entity; it does not verify new factual claims, score director credits or implement several rows per entity. Its target facts and known list are evaluator-side inputs, not part of the cleaner prompt.

## Optional: check the historical Hospital outputs

Use a local copy of the existing CoRe repository at commit `e6534139f5c6c27f5d5e02ea3ae391e86704e188`. The historical adapter is separate from the generic scoring entry point. It checks the bound manifest and only reads necessary Hospital inputs and responses; it never launches the original model runner or the TabClean program.

```sh
python3 -B verify_hospital.py --archive /path/to/CoRe-Benchmark
python3 -B verify_hospital.py --archive /path/to/CoRe-Benchmark --paired --report hospital-pairs.json
```

The second command adds `pairs.direct` and `pairs.program` for O-W, O-S and W-S. On O-W the program repairs 346 errors in both tables, loses 29 repairs and gains 23. Of the 29 losses, 16 are left alone and 13 receive a wrong replacement. In W, 15 of 242 edits with a strict majority disagree with that majority, including two correct repairs. Peer checks use other scored test records for the program and only the same 20-row chunk for the direct cleaner. They do not assert that a particular record was retrieved or used.

The JSON receipt includes file hashes, row counts, and metrics for original (O), word (W) and syllable (S) names. The direct cleaner receives 50 chunks of 20 rows per condition. TabClean uses a whole-table program with 150 development rows and is evaluated on the other 850 rows. These are **different information and scoring conditions**, not a ranking. As a check on the complete input, the O outputs reproduce (E,P,D,R) = (509,499,498,464) and (423,375,375,375), respectively. Passing the synthetic example does not require access to this archive.

## Optional: replay title and director outcomes on Movies

Download and extract [CoRe-submission-VE-M01-M05-historical.zip](https://github.com/hinsonver/CoRe-Benchmark/releases/download/v0.2.0-review-private-20261026/CoRe-submission-VE-M01-M05-historical.zip) separately. Check the [data guide](https://github.com/hinsonver/CoRe-Benchmark/blob/e6534139f5c6c27f5d5e02ea3ae391e86704e188/docs/data.md) for source terms. Point to the directory containing `BUNDLE.json`, not the ZIP or repository checkout. The scorer checks the pinned manifest and all 11 files it reads against SHA-256, executes no archive code and prints only aggregate JSON.

```sh
python3 -B score_movies.py --archive /path/to/historical-movies
```

Each model's factual screen selects the same 57 films for both prompts. Only the single-vowel variant (`near`, support 1) is scored. The construction plan maps each reply's local positions to three targets in a 20-row chunk, with 19 chunks per prompt. Missing or duplicate target mappings, screen entries or replies stop the replay.

- `title` counts matches to the original spelling (`famous.name` in the plan). Both the dirty and reference tables contain the altered spelling. This is not repair F1.
- `joint` also requires that the assigned director on that row remain unchanged after case and whitespace normalization, including spaces around commas. Any other director fails. Other columns are ignored.
- `both`, `standard_only` and `evidence_only` partition the films meeting the joint criterion under at least one prompt. For DeepSeek-V4-Pro the counts are 7, 3 and 16: title matches fall from 52 to 41, but joint successes rise from 10 to 23.

An explicit empty edit list is valid. The unusable fifth standard reply for GLM-5.3 contributes no successes; all three affected targets remain in the denominator of 57. These are descriptive counts, not significance tests.

## Tests and license

Run `python3 -B -m unittest discover -v`. To include the optional historical checks, set `CORE_TEST_ARCHIVE` to the Hospital checkout and `CORE_MOVIES_ARCHIVE` to the extracted Movies directory. Either can be set independently.

All examples in this folder are invented. No historical Hospital rows, third-party program outputs, credentials, or Movies data are redistributed here. The code and invented example are covered by the included [license](LICENSE); that notice does not cover separate historical inputs.
