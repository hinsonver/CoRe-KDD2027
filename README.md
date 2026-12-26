# CoRe: A Benchmark for Evaluating Knowledge Dependence in LLM-Based Data Cleaning

[Paper](paper/CoRe-KDD.pdf) · [Supplementary technical report](paper/CoRe-Supplementary-Technical-Report.pdf) · [Input formats and worked examples](cleaner-intake/README.md) · [CoRe diagnostic tools (ZIP)](paper/CoRe-cleaner-intake.zip) · [Data sources and licenses](THIRD_PARTY_NOTICES.md)

Jingru Yang, Honglu Zhang, Jiayi Mi, Ju Fan, Zheng Chen and Xiaoyong Du. Correspondence: Zheng Chen (202301050@muc.edu.cn).

CoRe compares how a cleaner handles the same errors when identifying values change. For example, TabClean repairs 375 Hospital errors on the original table and 369 on the word-based variant. The difference of six comprises 29 lost repairs and 23 gains. The paired evaluator reports which cells account for that difference.

## Try your own cleaner

Run these four examples from the repository root with Python 3.11. They use only the standard library and the bundled sample data. If you downloaded just the [ZIP](paper/CoRe-cleaner-intake.zip), unpack it and run the same commands from the extracted directory without the `cleaner-intake/` prefixes.

```sh
python3 -B cleaner-intake/pair.py cleaner-intake/example/pair.json
python3 -B cleaner-intake/pair.py cleaner-intake/example/pair-views.json
python3 -B cleaner-intake/pair.py cleaner-intake/example/years/pair.json
python3 -B cleaner-intake/score_joint.py cleaner-intake/example/joint/pair.json
```

| Example in Appendix F | What to look for |
| --- | --- |
| [Compare the same cells](cleaner-intake/README.md#compare-the-same-errors-across-two-conditions) | Each output repairs one of three errors. One repair is lost and another gained. |
| [Exclude disputed cells](cleaner-intake/README.md#score-with-and-without-disputed-cells) | The excluded cell accounts for the gain. The filtered comparison still has one loss. |
| [Trace a year choice](cleaner-intake/README.md#follow-a-change-in-the-selected-year) | The candidates stay the same. On row 0 the selection moves from the second year to the first. |
| [Check two fields together](cleaner-intake/README.md#score-your-own-title-and-director-outputs) | Both outputs correct two titles. The first keeps the assigned director in one of those records, the second in both. |

For one output, use [score.py](cleaner-intake/score.py) with the dirty and reference CSVs, a stable key, and either an edit list or a repaired CSV. To compare two conditions for **one cleaner**, adapt [pair.json](cleaner-intake/example/pair.json). Keep the records, error positions and information available to the cleaner aligned. Score fresh records (F) separately. Use [score_city.py](cleaner-intake/README.md#a-separate-check-preserving-an-assigned-city) for the assigned-city task.

### Score a cleaner on Hospital

Start with [the Hospital configuration](examples/hospital/pair.json) in a full checkout. It pairs the same 1,000 records in the [original table (O)](artifacts/raw_outputs/e4/inputs/hospital/) and the [word-based variant (W)](artifacts/raw_outputs/e4/inputs/hospital_surrogatewords/). These copies use the same headers for dirty and reference values. In the source files under `data/final/hospital/`, for example, the dirty table calls a field `provider_number` and the reference calls it `ProviderNumber`.

```sh
mkdir -p build
python3 -B cleaner-intake/pair.py examples/hospital/pair.json --report build/hospital-check.json
```

The example passes both dirty tables through unchanged. The report should show 509 errors left untouched on both sides (`all.errors_by_transition.UU`) and 18,491 valid cells preserved (`all.valid_by_transition.KK`). This checks the alignment. [Table 8 and Fig. 7](#re-score-the-saved-hospital-outputs) use a different population for TabClean: 423 errors after excluding the 150 development rows.

To evaluate your own cleaner, give it each `dirty.csv` separately. Keep `index` and the column names in both outputs. Reserve `clean.csv` for scoring.

1. Copy `pair.json` to `my-pair.json` in the same directory. Set `left.repaired` to the output for O and `right.repaired` to the output for W. Paths are relative to the JSON file. For edit lists, replace each `repaired` field with `edits` and supply the corresponding JSON path.
2. Set `cleaner` and `information` on both sides to the method and inputs you used. Keep the seven identity columns and their allowed changes as specified. If you held out rows, supply the same excluded keys on both sides and describe the cohort.
3. Run `python3 -B cleaner-intake/pair.py examples/hospital/my-pair.json --report build/hospital-result.json`. Use a new output name for each run. Inspect `all.lost`, `all.gained` and `fields` for changes by column.

For new comparisons, report both scores and rank cleaners on common test rows after excluding the disputed county cells. The [Hospital mask](cleaner-intake/README.md#score-with-and-without-disputed-cells) removes cells, not rows. On all 1,000 rows it excludes 25 cells and reduces the error count from 509 to 506. On TabClean’s test rows it excludes 24 and reduces the count from 423 to 420. Table 8 reports the unfiltered scores. For the available matching rows and the Beers city/state check, see [evidence groups](cleaner-intake/README.md#group-errors-by-the-available-evidence).

For the corresponding Beers comparison, start with [beers_orig](artifacts/raw_outputs/e4/inputs/beers_orig/) (1,000 rows, key `id`) and [beers_surrogatewords](artifacts/raw_outputs/e4/inputs/beers_surrogatewords/). The 2,410-row source table in `data/final/beers/` is not the evaluation sample.

## Reproduce the paper

| KDD display | Evidence and entry point |
| --- | --- |
| Figs. 1–3, Tables 1–4, 9–12 | [Benchmark tables](data/final/), [construction code](code/src/), [year counts and transitions](manuscript/figure_sources/evidence/), Report §§1, 4 and Table S18. Fig. 2 and Tables 1–3, 9 and 12 are examples or definitions in the paper. |
| Figs. 4–6, Tables 5–7, 13–16 | [Cluster inference](tools/replay_cluster_statistics.py), [screening](tools/check_screening.py), [reported tables](manuscript/tables/) and [plot data](results/figures/). The 980-row aligned comparison supplies error locations. Zero-shot evaluation scores all 1,000 rows. |
| Fig. 7, Table 8 and §8.2 | [Paired outcomes](data/diagnostics/) and [Hospital replay](#re-score-the-saved-hospital-outputs). DeepSeek is scored on 1,000 rows and TabClean on 850. See Report §§7.11–7.12 for the county exclusions and matching values in other rows. |
| Figs. 8–10, Tables 17–19 | [Paper figures](manuscript/figures/), [seed ranges](manuscript/tables/seeds.tex), [decoding counts](manuscript/tables/decoding.tex) and [continuation counts](results/derived/uniform_continuation.json). Report §§5–7 detail the underlying experiments. |
| Table 20 and §7 | [Rayyan replay](tools/check_rayyan.py): saved field judgments and a separate recount of TabClean cell outcomes. |
| Table 21 and §§6, 8.3 | [Replay the two prompts](#re-score-titles-and-directors-on-movies) on 57 films or [score a new cleaner](cleaner-intake/README.md#prepare-the-movies-task). Count a joint success only when both requirements hold on the same record. |
| Table 6 and §5.4 | [Check the aligned examples](cleaner-intake/verify_controls.py) against Report §6.4. Whole-table results use a different information setting. |
| Table 14 and §5.3 | Compare City alone with [City and State together](cleaner-intake/README.md#group-errors-by-the-available-evidence) in Report Table S21. The joint counts cover O, W and S. |

The [figure files](manuscript/figures/) retain descriptive names from the underlying analyses. Use the paper number in the first column to find the corresponding plot and counts.

| KDD figure | Plot | Data |
| --- | --- | --- |
| 5 · Assigned directors | [fig_director_rate.pdf](manuscript/figures/fig_director_rate.pdf) | [Rates by model](results/figures/fig7_near_models.csv) |
| 6 · Directed rewrites and spelling | [fig4_near_entity.pdf](manuscript/figures/fig4_near_entity.pdf) | [Counts by condition](results/figures/fig4_near_entity.csv) |
| 7 · TabClean losses and gains | [fig_tabclean_transitions.pdf](manuscript/figures/fig_tabclean_transitions.pdf) | [Paired outcomes](data/diagnostics/paired.csv) |
| 8 · Repair and reference examples | [fig_scoring_examples.pdf](manuscript/figures/fig_scoring_examples.pdf) | [Examples](results/figures/fig0_overview.csv) |
| 9 · Hospital city transfer | [fig_city_transfer.pdf](manuscript/figures/fig_city_transfer.pdf) | [Example rows](results/figures/fig_example_transfer.csv) |
| 10 · Hospital repair F1 | [fig6_scale.pdf](manuscript/figures/fig6_scale.pdf) | [Scores by model size](results/figures/fig6_scale.csv) |

Tables and figures prefixed with S belong to the [technical report](paper/CoRe-Supplementary-Technical-Report.pdf). The other display numbers refer to the paper. Report §5 gives commands for the [archived experiments](https://github.com/hinsonver/CoRe-Benchmark/tree/e6534139f5c6c27f5d5e02ea3ae391e86704e188). Run the diagnostic tools and figure checks below in this checkout.

### Offline checks in this checkout

```sh
python3 -B tools/data.py status
python3 -B tools/check_screening.py
python3 -B tools/check_rayyan.py
python3 -I -S supplements/beers-f-input-provenance/verify.py
```

Expect 27 screening summaries (eight main models plus OLMo, three datasets), with no all-target fallback. Rayyan uses **two inputs**: the audit has 948 differences; the pair used by TabClean has 960. After the development split, 461 of 498 edits match the reference on 808 errors; 434 reproduce a date conversion. The audit rechecks 114 scalar fields. The saved material does not suffice to repeat title retrieval or independently rejudge the 38 encoding cases. The Beers check verifies the input used for each of three runs and all 150 replies.

For the statistical replay use Python 3.11.16 and NumPy 2.4.6. Install dependencies once in a clean environment. For the figure scripts use ReportLab 4.4.10 and pypdf. The remaining commands are offline. Choose a new output path each time.

```sh
python3 -m pip install numpy==2.4.6 reportlab==4.4.10 pypdf==6.21.4
python3 -B tools/replay_cluster_statistics.py --output build/statistics.json
python3 -B -m unittest discover -s tests
python3 -B manuscript/figure_sources/check_precision.py
python3 -B manuscript/figure_sources/repair_contrasts.py --check
python3 -B manuscript/figure_sources/year_and_intake.py --check
python3 -B manuscript/figure_sources/tabclean_transitions.py --check
```

The [bound results](results/derived/cluster_statistics.json) use 50,000 draws. The 40 Hospital/Movies and eight Beers comparisons form separate Holm families. There are 240 known-subset settings. On the tested macOS arm64 environment the pinned statistical run matches the JSON byte for byte. Floating-point sums can differ in the last digits on other runtimes. The precision check uses integer counts before rounding. The three display checks compare the Table 5 projection, Fig. 3 and Table 8, and Fig. 7. They use counts and paired outcomes, not raw model text. To redraw Fig. 1 and relabel Figs. 5, 6 and 8–10 in a **working copy**, run [repair_and_preservation.py](manuscript/figure_sources/repair_and_preservation.py) and [label_panels.py](manuscript/figure_sources/label_panels.py) with Python; these overwrite the corresponding plot PDFs.

### Re-score the saved Hospital outputs

Use the original study's exact snapshot as a separate read-only input. If you already have it, skip the download and set `CORE_TEST_ARCHIVE` to its absolute path. Fetching the archive requires network access; scoring does not.

```sh
git clone --no-checkout https://github.com/hinsonver/CoRe-Benchmark.git ../CoRe-Benchmark
git -C ../CoRe-Benchmark checkout --detach e6534139f5c6c27f5d5e02ea3ae391e86704e188
export CORE_TEST_ARCHIVE="$PWD/../CoRe-Benchmark"
python3 -B cleaner-intake/verify_hospital.py --archive "$CORE_TEST_ARCHIVE" --paired --report hospital-pairs.json
python3 -B cleaner-intake/verify_county.py --archive "$CORE_TEST_ARCHIVE"
python3 -B cleaner-intake/verify_controls.py --archive "$CORE_TEST_ARCHIVE"
python3 -B -m unittest discover -s cleaner-intake
```

The adapter verifies the input manifest and file hashes. In `pairs.program.O-W.all`, 346 cells are repaired on both sides. Of the 29 losses, 16 are left alone and 13 get a wrong value. The 23 gains are 15 sample sizes and eight measure codes. On W, 382 edits yield 369 correct repairs. Fifteen edits disagree with a strict majority; two of them are correct. See [the paired outcomes](data/diagnostics/paired.csv) for the table of states (U: untouched, X: wrong replacement, R: repaired).

For Report Table S19, `verify_county.py` scores the same outputs with and without the disputed cells. For Table S20, group `pairs.program.O-W.cells` by `right.peers.support` and compare the left and right states. A matching value in one other row suffices for this count. The review rule in §8.2 requires a strict majority of the other rows for the same provider.

### Re-score titles and directors on Movies

Download the [Movies archive](https://github.com/hinsonver/CoRe-Benchmark/releases/download/v0.2.0-review-private-20261026/CoRe-submission-VE-M01-M05-historical.zip) separately. Verify the [published digest](data/manifests/SUBMISSION_DATA.json) and extract the archive outside this checkout. Set `CORE_MOVIES_ARCHIVE` to the directory containing `BUNDLE.json`.

```sh
export CORE_MOVIES_ARCHIVE="/absolute/path/to/historical-movies"
python3 -B cleaner-intake/score_movies.py --archive "$CORE_MOVIES_ARCHIVE"
python3 -B -m unittest discover -s cleaner-intake
```

For Table 21, `title` counts restored titles and `joint` counts those restorations that also preserve the assigned director on the same row. For DeepSeek, the standard prompt yields 52 restorations and 10 joint successes; the table-evidence prompt yields 41 and 23. Seven films meet both criteria under both prompts. See the [scoring rules](cleaner-intake/README.md#optional-replay-title-and-director-outcomes-on-movies) for how the scorer handles missing edits.

For the record-level comparison and the two-field F1 calculation, run the following from the repository root with both archive paths defined:

```sh
python3 -B cleaner-intake/verify_joint.py --archive "$CORE_MOVIES_ARCHIVE"
python3 -B cleaner-intake/verify_derived.py --archive "$CORE_TEST_ARCHIVE" --movies "$CORE_MOVIES_ARCHIVE"
```

The first command breaks down gains and losses in Table 21. The [second](cleaner-intake/README.md#compare-the-archived-cleaning-decisions) reports changes on the same cells, available evidence and prompt comparisons, including the 19 leave-one-group-out comparisons in §8.3. To run the toolkit tests, use `python3 -B -m unittest discover -s cleaner-intake`. Tests that require an archive skip when its path is unset.

## Data and experiment access

- [Tables](data/final/) use O (original), W (word-based), S (syllable-based) and F (fresh) conditions. Hospital and Beers include dirty/reference pairs. See [the file-level data notice](data/manifests/LICENSE_SCOPE.json) and [third-party terms](THIRD_PARTY_NOTICES.md). [Selected saved outputs](artifacts/raw_outputs/) and [anonymous numerical inputs](data/witnesses/) support different checks. The latter cannot reconstruct original prompts or predictions.
- For Movies, the directories in `data/final` contain provenance, not movie records. Follow the pinned [data guide](https://github.com/hinsonver/CoRe-Benchmark/blob/e6534139f5c6c27f5d5e02ea3ae391e86704e188/docs/data.md) and [download instructions](https://github.com/hinsonver/CoRe-Benchmark/blob/e6534139f5c6c27f5d5e02ea3ae391e86704e188/docs/github-delivery.md) for separately hosted history. Check [the archive digest](data/manifests/SUBMISSION_DATA.json) and your applicable terms. The historical archive stays outside this checkout.
- Use the [archived checkout](https://github.com/hinsonver/CoRe-Benchmark/tree/e6534139f5c6c27f5d5e02ea3ae391e86704e188) for the original study's full replay, including [baseline scoring](https://github.com/hinsonver/CoRe-Benchmark/blob/e6534139f5c6c27f5d5e02ea3ae391e86704e188/docs/baseline-scoring.md). Twelve Baran runs lack correction lists. For continuation, 12 earlier summaries differ from the uniform scorer; Table 19 uses the [uniform integer counts](results/derived/uniform_continuation.json).
- For fresh experiments start with `python3 -B tools/experiments.py --plan --experiment cleaning --dataset hospital --model local:qwen2.5-7b`. See [all eight routes](tools/experiments.py), [client dependencies](environment/requirements-experiments.txt) and the [execution guide](https://github.com/hinsonver/CoRe-Benchmark/blob/e6534139f5c6c27f5d5e02ea3ae391e86704e188/docs/experiment-execution.md). Use your own account and credentials. Check local configuration with `--preflight`; model catalogue lookup and paid generation are separate opt-in actions. Keep credentials and new responses outside version control. No new inference is necessary to check the reported numbers.

### Rayyan: replay or run TabClean

To check the saved results in §7 and Table 20, run `python3 -B tools/check_rayyan.py` **here**. The 948-difference audit table and the 960-difference TabClean input serve different purposes.

For a **new TabClean run**, use the [archived checkout](https://github.com/hinsonver/CoRe-Benchmark/tree/e6534139f5c6c27f5d5e02ea3ae391e86704e188) described under [Hospital](#re-score-the-saved-hospital-outputs). Its launcher reads the two Rayyan CSVs from `artifacts/raw_outputs/e4/inputs/rayyan/`. Follow the [execution guide](https://github.com/hinsonver/CoRe-Benchmark/blob/e6534139f5c6c27f5d5e02ea3ae391e86704e188/docs/experiment-execution.md) for the separate TabClean checkout, dependencies and your own provider configuration. If you do not already have [the specified TabClean revision](https://github.com/Wangyibo321/TabClean/tree/ae292b6ff8118c8786cd7c97364e9a8a07f00b62), fetch it once from the root of this repository:

```sh
git clone --no-checkout https://github.com/Wangyibo321/TabClean.git ../TabClean
git -C ../TabClean checkout --detach ae292b6ff8118c8786cd7c97364e9a8a07f00b62
export TABCLEAN_ROOT="$PWD/../TabClean"
```

Use absolute paths for both `CORE_TEST_ARCHIVE` and `TABCLEAN_ROOT`. The following preflight checks the files and configuration without contacting the model provider:

```sh
(
  cd "${CORE_TEST_ARCHIVE:?Set CORE_TEST_ARCHIVE to the archived CoRe checkout}" || exit 1
  python3 -B tools/experiments.py --experiment tabclean --dataset rayyan \
    --model custom:deepseek/deepseek-v4-pro --tabclean-root "${TABCLEAN_ROOT:?Set TABCLEAN_ROOT to the TabClean checkout}" --preflight
)
```

`resolved_inputs` should list the dirty and clean Rayyan tables, and `tabclean_source_verified` should be `true`. In an offline-only environment the preflight also lists any missing experiment dependencies and credentials and exits with status 3. The two directories have different roles: `--tabclean-root` selects the upstream program, not the data. In this repository [acquire_inputs.py](tools/acquire_inputs.py) can verify a separately obtained pair outside the checkout. It does not install those files for the launcher.

### Verify the checkout

For an integrity check from the repository root, run `shasum -a 256 -c MANIFEST.sha256` (or `sha256sum -c MANIFEST.sha256` on Linux). The [source snapshot inventory](SOURCE.sha256) identifies files copied unchanged from the archived checkout.
