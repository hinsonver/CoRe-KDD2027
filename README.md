# CoRe: A Benchmark for Evaluating Knowledge Dependence in LLM-Based Data Cleaning

[Paper](paper/CoRe-KDD.pdf) · [Supplementary technical report](paper/CoRe-Supplementary-Technical-Report.pdf) · [Input formats and worked examples](cleaner-intake/README.md) · [Download the scoring tools](paper/CoRe-cleaner-intake.zip) · [Data sources and licenses](THIRD_PARTY_NOTICES.md)

Jingru Yang, Honglu Zhang, Jiayi Mi, Ju Fan, Zheng Chen and Xiaoyong Du. Correspondence: Zheng Chen (202301050@muc.edu.cn).

CoRe compares how a cleaner handles the same errors when identifying values change. For example, TabClean repairs 375 Hospital errors on the original table and 369 on the word-based variant. The difference of six comprises 29 lost repairs and 23 gains. The paired evaluator reports which cells account for that difference.

## Try your own cleaner

From the repository root, use Python 3.11. The examples require only the standard library. No account, API key or GPU is needed for offline replay.

```sh
python3 -B cleaner-intake/pair.py cleaner-intake/example/pair.json
python3 -B cleaner-intake/score_city.py --targets cleaner-intake/example/city-targets.json --known cleaner-intake/example/city-known.json --edits cleaner-intake/example/city-edits.json
python3 -B -m unittest discover -s cleaner-intake
```

The first example repairs one of three errors on each side, but **not the same error** (`all.lost = 1`, `all.gained = 1`). The second counts one rewrite among two known entities. Two archive tests skip until you supply the saved Hospital outputs below.

Adapt [pair.json](cleaner-intake/example/pair.json). For each side supply the dirty and reference CSVs, a stable record key, and either a JSON edit list or a repaired CSV. Declare the varying columns, exclusions, row correspondence and information available to the cleaner. Use [score.py](cleaner-intake/score.py) for a single table. Only pair corresponding records under the same evaluation conditions. Fresh records (F) have no cellwise alignment with the original (O).

## Reproduce the paper

| KDD display | Evidence and entry point |
| --- | --- |
| Figs. 1–3, Tables 1–4, 9–12 | [Benchmark tables](data/final/), [construction code](code/src/), [year counts and transitions](manuscript/figure_sources/evidence/), Report §§1, 4 and Table S18. Fig. 2 and Tables 1–3, 9 and 12 are examples or definitions in the paper. |
| Figs. 4–6, Tables 5–7, 13–16 | [Cluster inference](tools/replay_cluster_statistics.py), [screening](tools/check_screening.py), [reported tables](manuscript/tables/) and [plot data](results/figures/). The 980-row aligned comparison supplies error locations. Zero-shot evaluation scores all 1,000 rows. |
| Fig. 7, Table 8 | [Paired outcomes and count summary](data/diagnostics/), or rescore the saved Hospital outputs as below. The two cleaners see different records and have different denominators. |
| Figs. 8–10, Tables 17–19 | [Paper figures](manuscript/figures/), [seed ranges](manuscript/tables/seeds.tex), [decoding counts](manuscript/tables/decoding.tex) and [continuation counts](results/derived/uniform_continuation.json). Report §§5–7 detail the underlying experiments. |
| Table 20 and §7 | [Rayyan replay](tools/check_rayyan.py): saved field judgments and a separate recount of TabClean cell outcomes. |

The technical report accompanies the shared experiments. Its S-numbered tables and figures retain their labels. Unprefixed references inside that report refer to the [archived study](https://github.com/hinsonver/CoRe-Benchmark/tree/e6534139f5c6c27f5d5e02ea3ae391e86704e188); the map above uses the KDD numbering. The archived study's landing page is **not** the source of the paired tool; use the directory or ZIP above.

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
python3 -B manuscript/figure_sources/repair_contrasts.py --check
python3 -B manuscript/figure_sources/year_and_intake.py --check
python3 -B manuscript/figure_sources/tabclean_transitions.py --check
```

The [bound results](results/derived/cluster_statistics.json) use 50,000 draws. The 40 Hospital/Movies and eight Beers comparisons form separate Holm families. There are 240 known-subset settings. On the tested macOS arm64 environment the pinned statistical run matches the JSON byte for byte. Floating-point sums can differ in the last digits on other runtimes. The three display checks compare the Table 5 projection, Fig. 3 and Table 8, and Fig. 7. They use counts and paired outcomes, not raw model text. To redraw Fig. 1 and relabel Figs. 6 and 10 in a **working copy**, run [repair_and_preservation.py](manuscript/figure_sources/repair_and_preservation.py) and [label_panels.py](manuscript/figure_sources/label_panels.py) with Python; these overwrite the corresponding plot PDFs.

### Re-score the saved Hospital outputs

Use the original study's exact snapshot as a separate read-only input. If you already have it, skip the download and set `CORE_TEST_ARCHIVE` to its absolute path. Fetching the archive requires network access; scoring does not.

```sh
git clone --no-checkout https://github.com/hinsonver/CoRe-Benchmark.git ../CoRe-Benchmark
git -C ../CoRe-Benchmark checkout --detach e6534139f5c6c27f5d5e02ea3ae391e86704e188
export CORE_TEST_ARCHIVE="$PWD/../CoRe-Benchmark"
python3 -B cleaner-intake/verify_hospital.py --archive "$CORE_TEST_ARCHIVE" --paired --report hospital-pairs.json
python3 -B -m unittest discover -s cleaner-intake
```

The adapter verifies the input manifest and file hashes. In `pairs.program.O-W.all`, 346 cells are repaired on both sides. Of the 29 losses, 16 are left alone and 13 get a wrong value. The 23 gains are 15 sample sizes and eight measure codes. On W, 382 edits yield 369 correct repairs. Fifteen edits disagree with a strict majority; two of them are correct. See [the paired outcomes](data/diagnostics/paired.csv) for the table of states (U: untouched, X: wrong replacement, R: repaired).

## Data and experiment access

- [Tables](data/final/) use O (original), W (word-based), S (syllable-based) and F (fresh) conditions. Hospital and Beers include dirty/reference pairs. See [the file-level data notice](data/manifests/LICENSE_SCOPE.json) and [third-party terms](THIRD_PARTY_NOTICES.md). [Selected saved outputs](artifacts/raw_outputs/) and [anonymous numerical inputs](data/witnesses/) support different checks. The latter cannot reconstruct original prompts or predictions.
- For Movies, the directories in `data/final` contain provenance, not movie records. Follow the pinned [data guide](https://github.com/hinsonver/CoRe-Benchmark/blob/e6534139f5c6c27f5d5e02ea3ae391e86704e188/docs/data.md) and [download instructions](https://github.com/hinsonver/CoRe-Benchmark/blob/e6534139f5c6c27f5d5e02ea3ae391e86704e188/docs/github-delivery.md) for separately hosted history. Check [the archive digest](data/manifests/SUBMISSION_DATA.json) and your applicable terms. For the TabClean Rayyan inputs, [acquire_inputs.py](tools/acquire_inputs.py) can verify a separately obtained pair. Neither payload is mirrored here.
- Use the [archived checkout](https://github.com/hinsonver/CoRe-Benchmark/tree/e6534139f5c6c27f5d5e02ea3ae391e86704e188) for the original study's full replay, including [baseline scoring](https://github.com/hinsonver/CoRe-Benchmark/blob/e6534139f5c6c27f5d5e02ea3ae391e86704e188/docs/baseline-scoring.md). Twelve Baran runs lack correction lists. For continuation, 12 earlier summaries differ from the uniform scorer; Table 19 uses the [uniform integer counts](results/derived/uniform_continuation.json).
- For fresh experiments start with `python3 -B tools/experiments.py --plan --experiment cleaning --dataset hospital --model local:qwen2.5-7b`. See [all eight routes](tools/experiments.py), [client dependencies](environment/requirements-experiments.txt) and the [execution guide](https://github.com/hinsonver/CoRe-Benchmark/blob/e6534139f5c6c27f5d5e02ea3ae391e86704e188/docs/experiment-execution.md). Use your own account and credentials. Check local configuration with `--preflight`; model catalogue lookup and paid generation are separate opt-in actions. Keep credentials and new responses outside version control. No new inference is necessary to check the reported numbers.

For an integrity check from the repository root, run `shasum -a 256 -c MANIFEST.sha256` (or `sha256sum -c MANIFEST.sha256` on Linux). The [source snapshot inventory](SOURCE.sha256) identifies files copied unchanged from the archived checkout.
