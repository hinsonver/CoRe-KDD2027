# Score a saved cleaner output

Use `score.py` to score a **new saved output**, not to generate predictions. It accepts either a keyed edit list or a complete repaired table. Python 3.9+; standard library only. No configuration, credentials, downloaded data or network connection is needed for the example. Run the commands below from this directory.

For ordinary repair use `score.py`; for aligned conditions use `pair.py`. To check whether a title repair also preserves the director, use [the joint scorer](#score-your-own-title-and-director-outputs). The ZIP contains invented examples. The [Hospital example](https://github.com/hinsonver/CoRe-KDD2027/tree/main/examples/hospital) needs the **complete KDD repository** because its config uses relative paths. Run `python3 -B pair.py /path/to/CoRe-KDD2027/examples/hospital/pair.json` from this toolkit first: both predictions initially point to the dirty inputs (509 errors left unchanged). Replace those paths with your own predictions. Movies uses a separate archive.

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

The predictions are prepared from the dirty table and saved output, without using reference values. E (errors) compares original dirty and reference strings exactly. P (predicted) counts distinct effective edits after case and whitespace normalization, including spaces around commas. Within a cell the last non-no-op edit wins; a later no-op does not cancel it. D (detected) counts edited errors; R (repaired) counts those edits that match the normalized reference. P−D is the number of originally correct cells edited; D−R is the number of edited errors still not repaired. The F1s are 2D/(E+P) and 2R/(E+P), both zero if E+P is zero. Ordered choices require the optional diagnostics below. The scorer does not estimate uncertainty or construct new conditions.

## Score with and without disputed cells

A bad reference can reward an unwanted edit. For new Hospital comparisons, use the same test rows and the same exclusion policy for every cleaner. Compare their scores **without the disputed county cells**, and report the original scores alongside them for comparison with earlier work. Excluding a cell does not establish a new correct value.

```sh
python3 -B score.py --dirty example/dirty.csv --reference example/reference.csv --key row_id --fingerprint
python3 -B score.py --dirty example/dirty.csv --reference example/reference.csv --key row_id --identity facility --edits example/edits.json --diagnostics example/views.json
python3 -B pair.py example/pair-views.json
```

The [single example](example/views.json) omits only facility `b` from the second score. The [paired example](example/pair-views.json) omits its counterpart too. The original comparison has three errors, one loss and one gain. The `filtered` comparison has two errors and one loss; the gain was at the omitted cell. For a single run read `all` and `filtered.all`; for a pair read, for example, `left.scores.all` and `filtered.left.scores.all`. Each population has its own state counts, scores and evidence summaries.

**Hospital.** In a copy of the repository's `examples/hospital/pair.json`, add this member to **both** side objects for a cleaner that saw the whole test table:

```json
{"diagnostics": {"mask":"hospital_county", "entity":"ProviderNumber", "visible":"test"}}
```

For `score.py`, save the member's value as a JSON object with an additional `"condition":"O"` (or the actual variant) and pass the file with `--diagnostics`. In Python, pass that object as `diagnostics=` to `score.score`. For a direct model run, specify the actual visible blocks rather than `"test"`. Leave out both peer settings if visibility is unknown.

The built-in policy checks the exact input tables for O, W and S (seed zero: W or W0, S or S0; other seeds: W1, W2, S1, S2). Use the canonical headers from the clean table and the original string `index` as key. For archived direct replies only, `_source_key` duplicates the original index in both inputs so that edits to `index` itself can be scored. Fresh records have no paired county positions. On the 1,000 Hospital rows, dropping the 25 CountyName cells leaves 506 of 509 errors and 216 of 219 identity errors. Other columns on those rows still count. Do not use row exclusions for this purpose.

**Your own policy.** Before scoring any predictions, bind a list of disputed cells to **each** input pair as in the examples: `mask.condition` must match the side; `mask.fingerprint` is the SHA-256 printed by `--fingerprint`; `mask.cells` contains distinct `[row_key, column]` pairs. The fingerprint covers the key name and both tables, including raw strings, headers and excluded rows, independent of row and column order. Create it from trusted inputs and keep the policy with the report. The scorer checks correspondence under the row and column maps. It cannot establish why a user-defined cell should be excluded.

`mask_cells` is the requested count; `eligible_mask_cells` counts only cells on test rows. `removed_cells` is zero in the original score and the eligible count in the filtered score. The cleaner's inputs and visible peer rows are unchanged. Recompute both scores for every comparator: intervals and significance marks do not transfer between populations.

## Group errors by the available evidence

For a single output use `--diagnostics`; in a pair add a `diagnostics` object to both sides. It can be empty on a side with no applicable rules. The peer and candidate settings described [below](#optional-evidence) may go inside this object or at side level, but do not specify a setting twice. To use a single rule, for example, pass `{"condition":"W","rules":{"beers":true}}` for Beers W.

For example, suppose a cleaner removes the state abbreviation from a city but leaves the state field blank. Run this in Python from the toolkit directory:

```python
from score import score

dirty = [{"key":"a", "city":"New Town OH", "state":"", "abv":"0.05%"}]
reference = [{"key":"a", "city":"New Town", "state":"OH", "abv":"0.05"}]
report = score(dirty, reference, key="key", edits=[["a","city","New Town"]],
               diagnostics={"condition":"O","rules":{"beers":True}})
print(report["diagnostics"]["city_state"])
```

The city repair counts (`city=1`), but the record still lacks a state (`both=0`). The two location errors contribute one R and one U to `by_tag["beers:location"]`. The ABV field plays no part in the joint decision.

| Setting | What to inspect |
|---|---|
| `entity` and `visible` | `peer:present` and `peer:absent` refer to the **other visible dirty rows** for the same raw key. Damaged, missing and target keys are separate. Absence in a block says nothing about other blocks. |
| `candidates` | `candidate:in` or `candidate:out` records whether the reference occurs among the choices. The selected position is in the cell's `choice`. |
| `rules.beers: true` | A city followed by its two-letter state with the state field blank yields two location errors. `city_state` counts eligible **rows**, city and state repairs, and their intersection (`both`). If either cell is excluded, omit that row from this joint count only. Two overlapping ABV checks compare the reference with the string after stripping % and with its compact three-decimal rendering. |
| `rules.hospital_s: true` | On verified S inputs only, the evaluator uses the 24 construction syllables to distinguish unique spellings (alone or alongside damaged English words), ambiguous spellings, digits, generic words and spacing. A unique synthetic word need not determine the cell. |
| `rules.movies: true` | Check thousands separators and trailing .0. For Year errors with three distinct four-digit values separated by whitespace, use the dirty input order. Do not also submit a candidate list for the same cell. |
| `rules.unmapped_ids: ["Id"]` | Explicitly declare columns containing identifiers assigned without a lookup map. Use a separate immutable key. Do not infer this condition from the column name. |

Read `diagnostics.by_tag` together with `diagnostics.sources`. Each group reports its error count, untouched errors (U), wrong replacements (X), repairs (R), and R divided by the group's errors. These groups **overlap**; do not add their counts. `normalized_equal` flags raw differences ignored by the value comparator. `unclassified` means no supplied rule applied. The count of edits to initially valid cells is separate (`valid_edits`); error groups have no F1 denominator.

In a pair, `lost` and `gained` always run left to right, grouped by the **named side's** evidence. For example, `right.diagnostics.by_tag["peer:present"].lost` counts repairs lost where the right input offered a match. To require a match on both sides, check both tag lists in `cells`. For a single run, error details are in `diagnostics.cells`. These checks describe the inputs; they cannot show which clues the cleaner used.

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

### Follow a change in the selected year

```sh
python3 -B pair.py example/years/pair.json
```

The two outputs each recover one year. In [the config](example/years/pair.json), row `"0"` has candidates 2001, 2002 and 2003. Selecting the first instead of the second loses that repair but gains one at `"1"` in the other range. Both cells have `same_candidates: true`; the valid name damaged on the left is preserved on the right (`fields.Name.valid_by_transition.MK = 1`).

If the input has no key, set `row["row_id"] = str(i)` for each `i, row` in `enumerate(input_rows)` **before** cleaning. Thus zero-based position 0 becomes `"0"`, not `"1"`. Keep that key with the record even if the output is reordered. The lists in this example enumerate the input ranges in ascending order; they are not derived from the answers.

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

### Which repairs have a matching example? (Paper Section 5.4, Report Section 6.4)

Use the [same archived checkout](https://github.com/hinsonver/CoRe-Benchmark/tree/e6534139f5c6c27f5d5e02ea3ae391e86704e188) as above. The second command also reads the [separate Movies archive](https://github.com/hinsonver/CoRe-Benchmark/releases/download/v0.2.0-review-private-20261026/CoRe-submission-VE-M01-M05-historical.zip); point `--movies` at the directory containing `BUNDLE.json`.

```sh
python3 -B verify_controls.py --archive /path/to/CoRe-Benchmark
python3 -B verify_controls.py --archive /path/to/CoRe-Benchmark --movies /path/to/historical-movies
```

- `aligned` reports [correct repairs, errors] for DeepSeek-V4-Pro on the same 980 Hospital test rows in O, W and S. Of 208 identity errors, 27 affect the provider number. For the rest, match the input provider number against the 20 corrected examples. All 79 errors with a matching provider are repaired in each table. With no matching provider, the counts are 98, 69 and 60 out of 102. The groups contain different hospitals. For F1 use the total edits (208, 208 and 204) as well as the error and repair counts.
- `city_elsewhere` and `city_in_name` use all 33 Hospital city errors, including the example rows. They check the city column in other input records for the same provider and the words of the city in the input hospital name, respectively. `beers_city_state` counts erroneous city fields containing both reference strings before splitting.
- `raha_baran` uses the saved identity-column counts for whole-table repair with **predicted** error locations, separately from the known locations in Table 6. Each list gives [errors, edits, repairs, edits at errors] in run order (seeds 0, 1, 2). Average the three unrounded repair F1 scores. Without `--movies`, only Hospital and Beers are included. These commands do not rerun detection or repair.

### County reference check (Supplementary Report, Section 7.11)

Use the same archived checkout as above. To reproduce Table S19, run:

```sh
python3 -B verify_county.py --archive /path/to/CoRe-Benchmark
```

For provider 10019, the script omits only the CountyName cell on each of the 25 original rows and its counterpart on W and S. It retains all inputs and predictions. Under `direct`, compare `identity.full.repair_f1` with `identity.excluded.repair_f1` for O, W0 and S0; suffixes 1 and 2 denote the other construction seeds. The original output is shared across seeds. The JSON also reports the aligned runs and the TabClean test rows. In `tabclean_O_W`, removing three common repairs leaves 29 losses and 23 gains. These are descriptive comparisons. For whole-table Baran, only totals survive for Hospital O, so the exclusion contrasts with O cannot be recovered.

## Score your own title and director outputs

```sh
python3 -B score_joint.py example/joint/pair.json
```

Both outputs restore two titles. The first preserves the assigned director on only one of those films, the second on both. In [the example](example/joint/pair.json), `a` succeeds twice. On `b`, the first output adds a credited director and the second keeps the assignment. On `c`, neither repairs the spelling. On `d`, both change the title and director to other values. The second output is a reversed CSV.

### Prepare the Movies task

Use the [separate Movies archive and data terms](#optional-replay-title-and-director-outcomes-on-movies) below. The following command checks the pinned plan and two input files and creates a **new local directory**. It does not generate predictions or use the authors' screens.

```sh
python3 -B score_joint.py --prepare /path/to/historical-movies --out task --cleaner my-cleaner
```

1. Run your method on `task/input.csv`. Keep `row_id` as a join key, outside the features. The archived grouping is in `chunks.json`: 19 lists of 20 keys. For local reply position `j` (1-based) in chunk `h` (0-based), use `chunks[h][j-1]`. Context rows can recur. For a chunked method, save the row decisions first, then extract each target's decision from its unique chunk. Record the context and supervision your method received. Whole-table and chunked runs can use the same scoring rule but do not have the same inputs.
2. Keep `targets.json` (row keys), `labels.json` (original title, assigned director and credited names), screens and scoring configuration **away from the cleaner**. Only the evaluator uses them. The archive's ordinary reference CSV still contains the altered spelling. For this task the original title comes from the construction plan.
3. Save your final triples as `task/my-edits.json`, or replace `"edits":"my-edits.json"` in `task/score.json` with `"repaired":"my-table.csv"`. Review the availability lists below before scoring. For two runs of one cleaner, add a second output with a different label, as in the example. Both outputs share the input, target keys, labels and screen. Paths are relative to the config.

```sh
python3 -B score_joint.py task/score.json --report task/result.json
```

### Inputs and counts

- Give one final `[row_key, column, new_string]` per edited cell, or supply all input rows and columns with their original keys in any order. Duplicate proposals, key edits, unknown keys, incomplete tables and missing files are errors. Use the same original keys on both runs; renumbering after a sort can silently pair different records. Only `Name` and `Director` at eligible targets are scored.
- Each output must declare `missing` (target keys with no reply) and `unusable` (keys with an unreadable reply). Both start empty in the template. For a failed chunk list **all its target keys**. Keep those rows unchanged in a full CSV and omit them from the edits. They stay in the denominator but receive no credit on either field. An explicit empty edit list with both lists empty means the cleaner returned no changes: every assignment is kept and no title is restored. The scorer cannot infer failed replies from omitted edits.
- Use `"cohort":"fixed"` for all targets (57 on Movies). To report independently screened targets use `"cohort":"screened","screen":"screen.json"`. For the four-row demo a valid screen is `{"cleaner":"demo","known":{"a":true,"b":true,"c":false,"d":false}}`. Supply a Boolean for **every** target for this cleaner. A missing or empty screen, a different cleaner name, or a screen in fixed mode stops scoring. Do not reuse another model's screen. Compare runs on a common population; a fixed-set result is not a measurement of what a cleaner knows.
- `states` uses T/U/X for restored, unchanged or otherwise edited titles; K/R/M for the assigned value kept, a replacement containing at least one full credited name, or any other replacement. Case, whitespace and spacing around commas are normalized. Only TK counts toward `joint`. A row marked `missing` or `unusable` has no two-letter state. These are counts, not F1 scores.
- For a pair, `comparison.keys` lists both successes, losses, gains and neither, in first-to-second order; `counts` gives their sizes. `gained_from_directed` lists TR → TK gains: both titles were restored but only the second output kept the assignment. Reports include row keys, not movie values. Keep the locally prepared data separate from the toolkit. Invalid submissions exit with status 2. An existing report is never overwritten.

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

To check the same replies through the **new-output format**, run:

```sh
python3 -B verify_joint.py --archive /path/to/historical-movies
```

This command converts the target decisions to keyed edits and to complete CSVs in reverse order, checks all four format pairings against each other and the archived counts, and prints aggregates only. `table` gives standard title and joint counts, table-evidence title and joint counts, then joint successes common to both. For DeepSeek, 15 of 16 gains are TR → TK; the remaining film had an unchanged title. All three losses leave the title unchanged while keeping the assignment. The three targets affected by GLM's unusable reply are counted separately in the breakdown of gains.

## Compare the archived cleaning decisions

Run the following with the [CoRe checkout at e6534139](https://github.com/hinsonver/CoRe-Benchmark/tree/e6534139f5c6c27f5d5e02ea3ae391e86704e188) and the [extracted Movies bundle](#optional-replay-title-and-director-outcomes-on-movies). These are the original input archives, not the toolkit or the KDD project directory. The program checks the two manifests and the files it reads, then prints aggregate JSON. All calculations use saved predictions.

```sh
python3 -B verify_derived.py --archive /path/to/CoRe-Benchmark --movies /path/to/historical-movies
```

For one question at a time:

```sh
python3 -B verify_derived.py --only cells --archive /path/to/CoRe-Benchmark --movies /path/to/historical-movies
python3 -B verify_derived.py --only support --archive /path/to/CoRe-Benchmark
python3 -B verify_derived.py --only joint --movies /path/to/historical-movies
```

### Which errors did a cleaner leave untouched?

`cells` compares DeepSeek-V4-Pro on the same 980 test rows of each table (construction seed 0). The direct run used the table alone. The aligned run also received error locations and 20 corrected examples. The instructions and context differ as well. O is the original table; W and S use words and syllables, respectively.

- Each transition starts with the direct decision and ends with the aligned decision: U = no effective edit, X = wrong replacement, R = repaired. `all` covers identity-column errors. `direct_U` selects only the errors left untouched in the direct run. For example, `beers.W.city.direct_U` gives 104 repairs out of 104. In `movies.W.Creator.direct_U`, 9 of 100 are repaired, 46 receive a wrong replacement and 45 remain unchanged. Read `Director` separately. `credits` combines these two columns; `without_Id` also includes titles.
- `common_U` restricts the comparison to city or credit errors left untouched in **all three** direct runs. This subset is selected after observing the outputs. `omit_reply` gives the range after dropping each of the 50 paired groups in turn, including groups with no selected errors. `omit_entity` removes each represented entity in turn. `X_minus_R` is the number of wrong replacements minus the number repaired among the selected errors.
- The direct scorer drops no-ops before selecting a cell's last edit. The aligned scorer takes the last proposal first. Proposals outside the input schema or row range are ignored in the archived run and counted under `unmapped_direct_proposals`. Each test row is checked against its saved counts.

### How many rows represent an entity?

Under `support.hospital` or `support.beers`, choose the archived model tag and a key such as `real|3|standard`. The three parts denote the name condition, rows per target and prompt. `real` and `control` count changes from the assigned city to the factual city under original and substitute names. `near` counts restorations of the original name. Each model uses its own known-entity screen.

- `hits` counts rows. `rate` averages the within-entity hit fractions. Since every included entity has the same number of rows in a setting, this equals hits divided by rows. `first_row_hits` counts hits on the target row shared with the one-row condition. The surrounding records change too.
- `groups`, `eligible_groups` and `nonzero_groups` count all replies, replies with screened targets, and replies with hits. For GLM-5.3 on Beers, the standard prompt gives 6/43 rows with one row per target and 23/129 with three. The latter hits occur in only three replies. `nonstandard_replies` counts replies without a parseable corrections list; `nonstandard_with_recovered_edits` counts those from which the archived parser extracted at least one proposal. A missing screen or reply file stops the calculation.
- `support.word` separately checks Hospital S. The evaluator locates damaged words against the reference. Each x matches any character, including x, when enumerating words from the 24 syllables. The category order is digit, ambiguous synthetic word, unique synthetic word, generic English term. Two spacing errors have different word counts. Of the 95 cells with a unique synthetic-word candidate, 77 have only that word damaged and 18 also have damaged English terms. `absent_token_single` restricts the 77 to those with no intact target word or complete answer in any other cell of the same 20-row input. Repairs require the **whole cell** to match.

### Which prompt would each score select?

`joint` uses the same single-vowel Movies inputs and paired replies as `verify_joint.py`. For each prompt, let T be the number of restored titles, K the number of assigned directors kept and n the number of usable targets. The marginal counts allow between max(0, T + K − n) and min(T, K) joint successes. These are set bounds, not confidence intervals. The observed count uses both decisions on each film.

`f1_terms` gives the numerator and denominator of repair F1 on the two target fields: 2T and the number of eligible films plus all effective edits to these fields. An unusable reply earns no credit and contributes no edits; its films remain eligible. The evaluator uses the original spelling and the assigned director, not the two columns of the archive's ordinary reference CSV.

Differences are table-evidence minus standard. Sign counts are ordered **negative, tied, positive**. `single_cases` indexes omitted groups from 1. Removing a group removes its three films from both prompts. `omit_one` and `omit_two` cover all 19 and 171 choices. They describe the sensitivity of these fixed outputs to the films included. The subsets overlap. For DeepSeek, exact fractions favor the table-evidence prompt on all 57 films (82/119 vs. 104/151). In eight one-group omissions, F1 favors the standard prompt while joint success still favors table evidence.

## Tests and license

Run `python3 -B -m unittest discover -v`. To include the optional historical checks, set `CORE_TEST_ARCHIVE` to the Hospital checkout and `CORE_MOVIES_ARCHIVE` to the extracted Movies directory. Either can be set independently.

All examples in this folder are invented. No historical Hospital rows, third-party program outputs, credentials, or Movies data are redistributed here. The code and invented example are covered by the included [license](LICENSE); that notice does not cover separate historical inputs.
