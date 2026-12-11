# SciFact Scientific Search Lab

See the [experiment index](experiments/README.md) for a short guide to baselines,
development experiments and the held-out comparison.

## Current result: final evaluation completed

The fixed **log TF + stemming** model and original baseline have now been evaluated
on all **300 official test queries**, searching all 5,183 papers. Final nDCG@10:
**0.5775 -> 0.6592**, Recall@100: **0.8836 -> 0.9166**, MRR@10:
**0.5438 -> 0.6177**. No models were refitted or tuned on final results.

Read [the final report](results/final_test/REPORT.md) for split/setup review,
paired confidence intervals, regressions, latency and limitations. The 190
set-aside train queries remain excluded. Both model versions and Country Search
are preserved. `final_evaluation.py` saves separate results and refuses to overwrite
an existing final-test directory. Older stage descriptions below retain their
historical statements about final queries not yet being run; this section and the
final report record the current state. Later TREC-COVID work is documented
separately in the [repository overview](../README.md).

This folder is separate from the existing `Country Search` project. It currently
contains the full corpus, query records, supplied qrels, query-overlap screening,
data validation, the full-corpus TF-IDF matrix builder, and query ranking.
The fixed development baseline has also been evaluated; see the evaluation section
at the end of this file for scores, conventions and failure examples.

## Start the search screen (ENG-18 / 12.3)

The improved screen is now available as `app_improved.py`, with **log TF + stemming**
selected by default. The Search version menu also offers **Original baseline**,
**BM25**, **BM25 + feedback**, **Hybrid — BM25 + semantic**, and **Hybrid + TinyBERT**.
The original `app.py` and every baseline model/run file are preserved unchanged.

```sh
# From the SciFact folder:
.venv/bin/python -m pip install -r requirements-experiments.txt
.venv/bin/python -m streamlit run app_improved.py --server.address=127.0.0.1 --server.port=8502 --server.headless=true --browser.gatherUsageStats=false
```

Open http://127.0.0.1:8502. Choose a version and click Search to compare. The result
caption records which version actually produced the displayed list. It uses the
saved evaluated candidate, without refitting or changing its parameters. Improved
and baseline models are cached separately and validated against recorded hashes.
The extensions reuse the separate development experiment in
`results/optional_extensions_dev`; their frozen implementations, models and saved
evaluation outputs are unchanged. Semantic and neural workers use the existing
`TREC-COVID/.venv-semantic` environment and local checkpoints, offline.
The screen labels cosine, BM25, RRF and raw TinyBERT scores separately. Feedback
shows its added words; TinyBERT shows each result's earlier hybrid rank.
The app retains the lexical models and one persistent neural worker in a
Streamlit resource cache. The encoder, semantic index and TinyBERT load on first
use, then serve different queries without reloading. Browser refreshes or closing
and reopening a tab reuse these resources while the server process stays alive.
Stopping or restarting Streamlit clears them. Unexpected worker exits are
recovered on the next search. Local artifacts are validated before reuse, with
full checksum validation on initial load or detected file changes.
The main request timer includes first-use loading and worker startup but excludes
browser rendering. It differs from the saved evaluation's warm scoring timings.
All five Streamlit tests pass, including live searches checked against saved
rankings, method switching, negative TinyBERT scores, and clearing failed results.
The prior two-version screen is saved at `results/ui_extensions/app_improved_before.py`.

To run the original baseline-only screen, use the original command below:

From the SciFact folder, using the existing environment and index:

```sh
.venv/bin/python -m streamlit run app.py --server.address=127.0.0.1 --server.port=8501 --browser.gatherUsageStats=false
```

Open http://127.0.0.1:8501 in a browser. Enter a scientific query, choose 5, 10 or
20 results, and click Search. Each result displays the paper title, original
SciFact ID, cosine score and an expandable full abstract. The first abstract opens
automatically. Query processing uses the same saved baseline index as the command
line and saved development run; the screen does not refit or tune it.

For setup on another machine, keep this SciFact folder's data files with the code,
then run from the folder:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python validate_data.py
.venv/bin/python build_tfidf.py
.venv/bin/python -m streamlit run app.py --server.address=127.0.0.1 --server.port=8501 --browser.gatherUsageStats=false
```

`requirements.txt` lists the direct pinned dependencies and core numerical runtime;
`requirements-lock.txt` captures all installed package versions used to verify the
screen. Use Python 3.11 for this environment. If port 8501 is busy, select another
port and open that address. Stop the server with Ctrl+C in its terminal. After
rebuilding the index, submit another search to load the new configuration; if
replacing artifacts without changing the configuration, restart the server.

Blank submissions show a prompt and clear previous results. Queries without known
terms show a no-match message. The engine is cached between searches; normal typing
does not run a search until the form is submitted. File/index failures show an
actionable error with expandable details.

ENG-18 / 12.3 is complete: the local screen runs, searches the full corpus and
displays ranked source documents. All 11 tests passed, including form submission,
agreement with the saved development preview, source abstract visibility, result
counts, clearing stale results, and unknown queries. A browser check searched
`diffusion imaging newborn brain` and showed paper 4983 first with cosine 0.2647.
This is an interface check, not relevance evaluation or a final-query test.

## Run

From this folder:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python compare_queries.py
```

The default screening cutoff is 0.50; `--threshold` changes which rows appear in
the review table. It never changes split membership. Rerunning overwrites generated
reports, including the pending review column; save human decisions separately.

## Method

Compare all 809 train queries with all 300 test queries (242,700 pairs).
Lowercase the text and extract Unicode letter/number tokens. Punctuation separates
tokens (including hyphens and decimal points). Keep numbers, negations and common
words; do not stem. Convert tokens to sets and calculate:

`Jaccard = count(shared tokens) / count(tokens in either query)`

Repeated words and word order do not affect this score. A score of 1 therefore
does not necessarily mean identical sentences. `normalized_exact` additionally
compares the full normalized token sequences, preserving order and repetitions.

The script reads only query IDs from qrels to determine split membership; it does
not use document IDs or judgment scores for similarity. No retrieval rankings,
evaluation scores, or split modifications are produced.

## Reports

- `results/query_overlap/all_pairs.tsv`: every pair, score, token counts and exact-match flag.
- `results/query_overlap/review_candidates.tsv`: pairs scoring at least 0.50,
  with both texts, shared/differing tokens, and a pending review field.
- `results/query_overlap/summary.json`: counts, settings, versions and input hashes.

The first screening run found 156 candidate pairs involving 148 train queries and 132 test
queries. Two pairs have identical normalized sequences; three have identical word
sets. These counts are screening results, not a confirmed number of related claims.
That original screening report remains unchanged. The agent review and draft split
are documented below; independent technical review is still pending.
Word overlap can miss paraphrases and flag unrelated
claims that happen to share vocabulary. The cutoff is exploratory, not validated.

Sanity checks verified the hand-worked sleep example (0.50), disjoint vocabulary
(0), number/negation preservation, and set behavior with repeated/reordered words.
Input checks verify unique nonempty IDs/text, valid split references, disjoint
split IDs, and coverage of all query records.

The user clarified that Linear is directional guidance and deferred review until
the end. The split remains a working draft, with uncertainty recorded; intermediate
Linear approvals are not a blocking requirement. Explain each new step before
implementing it, as requested for learning.

## Data sources

Downloaded 2026-11-13 from the BEIR-maintained Hugging Face repositories:

- `data/raw/queries.parquet`: https://huggingface.co/datasets/BeIR/scifact/resolve/main/queries/queries-00000-of-00001.parquet
- `data/raw/qrels/train.tsv`: https://huggingface.co/datasets/BeIR/scifact-qrels/resolve/main/train.tsv
- `data/raw/qrels/test.tsv`: https://huggingface.co/datasets/BeIR/scifact-qrels/resolve/main/test.tsv
- `data/raw/corpus.parquet`: https://huggingface.co/datasets/BeIR/scifact/resolve/59b30fe/corpus/corpus-00000-of-00001.parquet

The reports record SHA-256 hashes of the local input files for reproducibility.

## Agent-reviewed draft split (2026-11-13)

The user authorized an autonomous review and draft split, stopping before retrieval.
See `results/draft_split/REVIEW.md` for the review package and limitations.

- Development: 619 original train queries.
- Final: all 300 original test queries, unchanged.
- Set aside: 190 original train queries (163 related, 27 uncertain).

The split is the current working draft. Original queries and judgments are unchanged.
The full corpus has now been downloaded and validated. TF-IDF retrieval and saved
development rankings are implemented. No held-out evaluation or Linear approval
occurred. Review is deferred at the user's request.

Run `.venv/bin/python prepare_draft_split.py` to regenerate the split from saved
review queues and explicit agent decisions. This validates the raw input hashes,
decision coverage, group membership, related-query paths and propagation coverage.
The script is deterministic; it does not perform or invent review decisions.
Preserve `results/query_overlap/agent_decisions.txt` and the saved review queues.

## Full corpus validation

Run `.venv/bin/python validate_data.py` from this folder. The saved report is
`results/data_validation.json`. It verifies:

- 5,183 documents with unique nonempty string IDs, titles, and abstracts.
- All 919 train and 339 test judgment rows reference existing queries and documents.
- No duplicate query/document judgment pairs within either split.
- The 619/300/190 working groups account for all 1,109 queries without overlap.
- The original reviewed query and qrel file hashes remain unchanged.

Validation checks references in final judgments without running rankings or metrics.
The query split scripts fingerprint only their query/qrel inputs, so adding the
corpus does not invalidate the earlier review. The corpus hash and source URL are
recorded separately in the validation report. Validation passed on 2026-11-13.

## TF-IDF document matrix (ENG-17, representation step)

From this folder, run:

```sh
.venv/bin/python -m unittest discover -s . -p test_tfidf.py -v
.venv/bin/python build_tfidf.py
```

The builder fits only the 5,183 corpus documents, using title + newline + abstract.
There is no title boosting. It uses lowercase word unigrams, keeps one-letter
tokens and numbers, and applies neither stemming nor stop-word removal. Punctuation
separates tokens; negations such as `not` and `no` remain. TF is the raw occurrence
count. Smoothed IDF is `ln((1 + N) / (1 + document_frequency)) + 1`; vectors are
L2-normalized. This differs from the unsmoothed IDF in Country Search.

Saved under `data/index/tfidf_baseline/`:

- `document_matrix.npz`: compressed SciPy CSR matrix; each row is a paper.
- `document_ids.json`: row-to-SciFact-ID mapping in original corpus order.
- `vocabulary.json`: token-to-column mapping.
- `idf.npy`: IDF values in column order.
- `vectorizer.joblib`: locally fitted transformer for later query transformation.
- `build_config.json`: settings, versions, corpus hash, artifact hashes and checks.
- `preview.json`: strongest word weights for the first three papers, for inspection.

Tests check the hand-calculated smoothed-IDF and repeated-word weights, preservation
of numbers/negation/single-letter terms, and transformation of synthetic queries
without changing the fitted vocabulary or IDF. The builder verifies finite,
nonzero, normalized rows, saved-artifact round trips, and reproduction of every
paper vector using the reloaded transformer. It does not read query records or qrels.

The matrix builder does not rank queries or run final evaluation.

## Query ranking (ENG-17, search step)

From this folder:

```sh
.venv/bin/python search.py --query "diffusion imaging newborn brain" --top-k 5
.venv/bin/python search.py --development-query 263 --top-k 5 --output results/search_preview.json
.venv/bin/python -m unittest discover -s . -p 'test_*.py' -v
```

Search loads the saved fitted vectorizer and transforms the query without fitting
again. Since document and query vectors are L2-normalized, their sparse dot product
is cosine similarity. It returns positive-score papers in descending order, with
exact ties broken by SciFact ID string ascending. It returns up to `top-k` results;
it does not fill the list with zero-score papers. Blank or entirely unknown queries
return an empty result with status `no_matching_terms`. Unknown words in a mixed
query are ignored and listed explicitly.

Each result contains rank, original document ID, title, abstract (`text`) and cosine
score. Scores measure text similarity, not probability or factual agreement. The
engine verifies saved-artifact and corpus hashes and row/ID alignment before use.
Ranking reads no judgments. The CLI's `--development-query` option reads the saved
split only to restrict demonstration IDs to the working development group.

Timing starts after the engine loads, includes query transformation, token
diagnostics, sparse scoring, sorting and result assembly, and excludes model/file
loading, JSON serialization and display. A single demonstration is not a latency
benchmark. Output records the index configuration hash and ranking/timing rules.

No final-query ranking or evaluation has been run.

## Saved development run (ENG-17 / 12.2 complete)

From this folder:

```sh
.venv/bin/python save_development_rankings.py
```

This runs only the 619 working development queries against all 5,183 documents.
Every query returned 100 positive-score papers, producing 61,900 ranking rows.
It then loads a fresh engine and repeats the entire run; query IDs, paper IDs,
ranks and floating-point scores must match exactly. The saved TSV is read back
and compared with the second run as well. Timings are excluded from equality
because they naturally vary.

Files under `results/runs/scifact_tfidf_baseline_dev/`:

- `rankings.tsv`: query ID, paper ID, rank and cosine score (17 significant digits).
- `queries.jsonl`: the exact development query subset used in numeric ID order.
- `per_query.jsonl`: first-pass latency, result counts and unknown-token diagnostics.
- `repeat_per_query.jsonl`: second-pass timing and diagnostics.
- `index_config.json`: a copy of the fitted index settings, versions and hashes.
- `run_summary.json`: counts, latency summary, input/code/output hashes, runtime
  versions, timing conventions and reproducibility checks.

The initial run passed both reproduction checks and all nine tests. Mean measured
search time was approximately 4.95 ms per query, median 5.04 ms, and p95 5.48 ms
on this machine. These are first-pass in-process measurements without explicit
warmup; they include query processing, sparse scoring, sorting and result assembly,
but exclude engine loading and output writes. Subsequent timings can differ.

The run reads no relevance judgments and computes no quality metrics. Final and
set-aside queries are not searched. Rerunning replaces this run directory's generated
files, so copy it first if preserving timings from a particular execution matters.

ENG-17 / 12.2 now satisfies the agreed completion criteria: TF-IDF/cosine retrieval,
IDs/titles/abstracts/scores, saved top-100 development rankings, recorded settings
and versions, and a successful independently loaded repeat. The minimal Streamlit
interface and development evaluation are documented separately in this README.

## Development evaluation (ENG-19 calculation work and ENG-20 results)

The 619 saved development rankings have now been evaluated with supplied train
judgments. Results: mean nDCG@10 **0.5981**, mean Recall@100 **0.9117**, MRR@10
**0.5549**. The original mean search latency is **4.95 ms**. The baseline index,
rankings and query split were kept fixed. No final/set-aside evaluation or
improvement experiment has been run.

Read `results/evaluation/tfidf_baseline_dev/REPORT.md` for a plain-language report,
the worked example, conventions, limitations and suggested Linear comments.

From this folder:

```sh
.venv/bin/python evaluate.py
.venv/bin/python inspect_weak_results.py
```

The first script uses ir-measures with explicit pytrec_eval and MS MARCO providers
for nDCG/recall and cutoff RR respectively. It checks all results against direct
arithmetic, validates saved input hashes and IDs, and preserves the saved ranking
order even for cosine ties. It reads only train qrels, filtered to development IDs.
The second script inspects three selected weak development queries using the same
index, records expected/returned abstracts and token contributions, and locates
expected papers beyond 100 diagnostically. It does not change the saved rankings.

Saved in `results/evaluation/tfidf_baseline_dev/`:

- `per_query.tsv`: all 619 queries' nDCG@10, Recall@100, RR@10, original latency
  and relevant-document count/rank diagnostics. MRR@10 is the mean of RR@10.
- `aggregate.json`: averages, counts, latency conventions and validation outcomes.
- `evaluation_config.json`: thresholds, gains, unjudged/tie policies, providers,
  versions and input/code hashes.
- `worked_example.json`: manual/library agreement for the teaching example.
- `WEAK_RESULTS.md` and `weak_results.json`: three failure explanations with source
  text and score contributions; these are illustrative, not representative samples.
- `REPORT.md`: results and review notes.

The expanded test suite has 15 passing tests. ENG-20 deliverables are complete.
ENG-19 calculation implementation/checks are complete; independent human technical
review is deferred until the end per the user's preference, not claimed as done.

## Controlled improvement experiments (ENG-22 and ENG-23)

Ten configurations (including a freshly reproduced baseline control) have been
implemented and evaluated on the same 619 development queries. The strongest
development candidate is **logarithmic TF plus Snowball stemming**:

| Metric | Baseline | Candidate |
| --- | ---: | ---: |
| nDCG@10 | 0.5981 | 0.6850 |
| Recall@100 | 0.9117 | 0.9323 |
| MRR@10 | 0.5549 | 0.6480 |

There are 190 nDCG wins, 378 ties and 51 regressions. These are development-selected
results, not final-test evidence. Original app/index/rankings/evaluation/query split
and Country Search files are unchanged (161 protected file hashes verified).

Read `results/experiments/REPORT.md` for the complete leaderboard, what helped or
failed, real examples, low-cosine diagnosis, timing/size costs, uncertainty, commands
and suggested Linear comments. `leaderboard.tsv`, `findings.json`,
`comparison_examples.json`, and `cosine_diagnosis.json` provide the underlying data.
Every configuration has an isolated saved model, top-100 rankings (or fewer positive
matches, explicitly recorded), per-query metrics/deltas and a configuration summary.

The baseline Streamlit app remains the default. To try the candidate separately,
from this folder:

```sh
.venv/bin/python -m pip install -r requirements-experiments.txt
.venv/bin/python experiment_search.py --name tfidf_log_stemming --query "diffusion imaging newborn brain" --top-k 5
```

`requirements-experiments-lock.txt` pins the full tested experimental environment.
The baseline requirements files were retained. The full suite now has 19 passing
tests; four optional experiment tests skip when experiment packages are absent.

Cosine is not relevance probability: log TF improved ranking while lowering average
top cosine. BM25 uses a different score scale. No cosmetic score inflation was used.
Models were reloaded and checked on all 619 queries; 5,000-draw paired bootstrap
intervals (including shared-judgment clusters) are exploratory, not corrected for
model selection. Final/set-aside queries were not evaluated. ENG-22 and ENG-23
deliverables are complete; final selection/testing remains a separate step.
