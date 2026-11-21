# Run and reproduce TREC-COVID search

Use Python 3.11. The existing workspace environment at `SciFact/.venv` contains
the exact packages used for these runs. `requirements-lock.txt` records the same
pinned experimental environment. Shared `SciFact/build_tfidf.py`,
`SciFact/experiment_models.py` and `SciFact/evaluate.py` must remain beside this
project because the TREC-COVID code imports them. Preserve original datasets,
models and results when moving the project.

## Try an existing saved model

For the local Streamlit interface, run from the workspace root:

```sh
SciFact/.venv/bin/python -m streamlit run TREC-COVID/app.py --server.address=127.0.0.1 --server.port=8503 --server.headless=true --browser.gatherUsageStats=false --server.fileWatcherType=none
```

Open http://127.0.0.1:8503. All eleven search versions are selectable; the original
baseline is the default and additional variants are labeled exploratory. One
model is retained at a time to limit memory. This app uses the same saved ranking
implementations as the CLI below and does not evaluate or refit models.

Select **Original TF-IDF + Rocchio — exploratory** to compare original and expanded
rankings side by side, with added terms and first-pass feedback papers. This
loads `results/rocchio/model_spec.json` and verifies its frozen implementation,
settings and original index. Both columns share that index; no second index is
built or loaded. Rocchio time covers both retrieval passes and query expansion;
the separate original comparison has its own timer. Loading is excluded.

Select **Filtered Rocchio — compare all three** for three columns with TF-IDF,
original Rocchio and filtered/weaker Rocchio. It loads the checksum-verified
`results/rocchio_filtered/model_spec.json` and frozen stop-word list. Comparison
rankers share the original matrix; no extra index is loaded or fitted. Inspect
both added-term lists, shared feedback paper IDs and excluded feedback words.
Each retrieval timer excludes the other searches and model loading. Original
TF-IDF remains the default; the original Rocchio two-column view is available.

Select **BM25 + Rocchio-style feedback — compare BM25** for a two-column BM25
comparison. It uses the frozen BM25 feedback experiment settings and verifies
its source checksums and the small extracted transform at
`results/interface_bm25_rocchio_assets/vectorizer.joblib`. This fitted transform
was extracted from the original TF-IDF model without fitting again, and checked
against all 50 saved feedback traces. It transforms only the five first-pass
paper records during a new search, so only BM25's large index is retained.
`prepare_bm25_feedback_ui.py` creates and verifies these assets in a fresh copy
when that directory does not exist; it refuses to overwrite existing assets.
Both displayed rankings are calculated for the entered query. Total feedback
latency includes both BM25 passes and feedback construction, excludes loading,
and reuses the first pass for the original comparison column.

Select **Semantic search — exploratory** for standalone semantic search, or
**Hybrid retrieval — compare all four** for BM25, BM25 with feedback, semantic
and hybrid columns. The app invokes the frozen semantic CLI worker through
`.venv-semantic/bin/python`, then releases its index/process before loading BM25.
Keep that separate environment, its pinned model snapshot and the full dense
index from the semantic experiment. No new package installation in SciFact's
environment, model fitting, downloading or evaluation happens during a UI search.

The last query's complete top-1,000 semantic candidate list is cached with source
and asset fingerprints; a new query runs the worker again. Display count changes
keep both hybrid candidate depths at 1,000. The fusion table shows component
ranks and RRF scores (k=60). Semantic timings can be reused from cache; hybrid
time sums semantic retrieval, shared BM25 retrieval and fusion, excluding loading
and the extra feedback comparison. Four-way result abstracts start collapsed.

Select **Hybrid + TinyBERT — compare all four** for BM25, BM25 with feedback,
hybrid and neural-reranked hybrid. `tinybert_streamlit.py` invokes the frozen
`tinybert_reranker.py` in `.venv-semantic`; it does not change the evaluated model
or ranking code. The parent releases BM25 before the neural worker loads.
The last complete comparison is cached with asset/source fingerprints.

The app always creates the full top100 hybrid set before reranking and validates
that the output preserves every candidate ID and its original hybrid rank/score.
Only afterward is the display sliced to5/10/20. The movement dataframe includes
all candidates and their truncation flags. Model-loading time and the extra
feedback comparison are excluded from the hybrid+TinyBERT timer. Shared steps
overlap, and cached timings are labeled. Baselines and the TF-IDF default remain
available. The neural experiment's own reports/rankings remain unchanged.

From the workspace root:

```sh
SciFact/.venv/bin/python TREC-COVID/search_index.py --name baseline --query "weather climate coronavirus" --top-k 5
SciFact/.venv/bin/python TREC-COVID/search_index.py --name bm25 --query "weather climate coronavirus" --top-k 5
```

Other explicit names: `improved`, `log_only`, `stem_stopwords`. Baseline is the
default. BM25 and the other additional variants are labeled exploratory; no app
default was switched after viewing these scores. Output contains original IDs,
titles, abstracts, ranks and scores. BM25 scores are not comparable numerically
with cosine scores. The CLI verifies the saved model hash before loading and does
not read qrels. Loading can take longer than the separately reported search time.

## Check saved artifacts and tests

```sh
SciFact/.venv/bin/python -m unittest discover -s TREC-COVID -p 'test_*.py' -v
SciFact/.venv/bin/python TREC-COVID/verify_artifacts.py
```

The test suite covers missing text, zero rows, ID corruption, save/reload, graded
metrics/cutoffs, a single unusable bootstrap cluster, streamed BM25 equivalence,
filtered-vector equivalence and all-stopword edge cases. The audit verifies saved
checksums and original-project preservation. It does not refit or rerun scores.

## Fresh reproduction

Use a separate working copy for a new run. The scripts intentionally refuse to
overwrite existing output/index directories. Do not delete the recorded results
to reproduce a run. Keep shared source files and raw archive available; do not
copy the old generated results into the new output tree.

```sh
python3.11 -m venv TREC-COVID/.venv
TREC-COVID/.venv/bin/python -m pip install -r TREC-COVID/requirements-lock.txt
```

Place the matched public archive in
`TREC-COVID/data/downloads/trec-covid.zip` (or the downloader's `.zip.part` path).
The source URL and expected MD5 are recorded in `plan.json`; the inspector
verifies the published checksum and raw-file identities. No API credentials,
GPU, cloud service or paid account is required.

From the fresh workspace root, execute sequentially:

```sh
TREC-COVID/.venv/bin/python TREC-COVID/inspect_data.py
TREC-COVID/.venv/bin/python -m unittest discover -s TREC-COVID -p 'test_*.py' -v
TREC-COVID/.venv/bin/python TREC-COVID/check_resources.py
TREC-COVID/.venv/bin/python TREC-COVID/verify_artifacts.py
TREC-COVID/.venv/bin/python TREC-COVID/build_full_indexes.py
TREC-COVID/.venv/bin/python TREC-COVID/evaluate_indexes.py --phase evaluation
```

The sample audit creates the prerequisite verification record if absent on a fresh
setup. Full build/evaluation use original SciFact protection/frozen-run manifests;
those preserved source artifacts must be available. Models run one at a time and
workers check a sampled 3 GiB peak-RSS guard. If a worker fails, inspect its log
and any partial output instead of silently reducing the corpus or changing settings.

The optional exploratory phase reproduces the three declared variants only:

```sh
TREC-COVID/.venv/bin/python TREC-COVID/evaluate_indexes.py --phase exploratory
TREC-COVID/.venv/bin/python TREC-COVID/prepare_reports.py
TREC-COVID/.venv/bin/python TREC-COVID/verify_artifacts.py
```

Current source includes the sparse-zero repair, so a fresh exploratory run should
not need the historical stop-word retry. The recorded original run keeps its
failed attempt/source and `stopword_repair.json`; `comparison_completed.json`
is the completed exploratory aggregate. Exact model bytes can depend on source
serialization, while ranks should match and scores should agree within 1e-12.
Hardware, load and filesystem cache affect measured time and peak memory.

## Interpreting results

Read `results/SUMMARY.md`, then `results/evaluation/REPORT.md` and
`results/exploratory/REPORT.md`. Relevance settings are frozen in each phase's
protocol. Never feed raw -1 sentinels as negative nDCG gain; they are unjudged.
Recall is uncapped and cannot reach 1 here. Exploratory scores do not provide
independent final confirmation of a newly selected model. All 50 queries share
one connected relevant-paper group, so a meaningful cluster-bootstrap interval
cannot be estimated.

The evaluation did not change app defaults or publish an external service. The
local TREC-COVID Streamlit app was added afterward at the user's request. No
external messages or handover approval are implied. A live demonstration/feedback
round remains separate from these reproducible artifacts.
