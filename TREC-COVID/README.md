# TREC-COVID Scientific Search

Start with the [repository overview](../README.md), [setup guide](../docs/setup.md) or
[experiment catalogue](experiments/README.md). Reports below retain historical
implementation detail. Downloaded assets and local rollback snapshots are excluded
from Git; their references describe the prepared workstation. See the
[repository boundary](../docs/repository-guide.md#what-stays-local).

## Open the custom search frontend

```sh
SciFact/.venv/bin/python TREC-COVID/web/server.py
```

Open http://127.0.0.1:8512. This is the approved custom journal/library interface,
connected to the same fixed search pipeline, cache and feedback store. Search
settings and the Streamlit application are unchanged. See `web/README.md` for
operation and verification. The current Streamlit version and its assets are
also saved under `results/custom_html_frontend_v1/streamlit_saved/`.
This runs locally; deployment remains a separate step.

## Open the Streamlit search app

From the workspace root:

```sh
SciFact/.venv/bin/python -m streamlit run TREC-COVID/app.py --server.address=127.0.0.1 --server.port=8503 --server.headless=true --browser.gatherUsageStats=false --server.fileWatcherType=none --client.toolbarMode=viewer
```

Open http://127.0.0.1:8503. The main app has a query box and Search button;
there is no algorithm selector, result-count selector, Compare option or backend
switch. It always uses **BM25 + MiniLM + Haiku — unique papers**:
PostgreSQL-built BM25 retrieves up to 1,000 candidates → select 100 distinct
verified publications → MiniLM FP32/batch 8 reranks 100 → Haiku with the clearer
relevance prompt reorders 20. Initially five papers are displayed. **Show 5 more
papers** reveals the next five from the same completed ranking, up to 100, without
another retrieval, model pass or API request. A successful new search resets the
view to five. The ranking settings, cache limits, usefulness feedback, retry
policy and spending caps are retained.

The question comes first and the papers follow a compact result summary.
The journal/library design uses a warm paper background, dark ink, muted teal
actions and a locally served Source Serif 4 font. Result rows show quiet rank
numbers, short abstract excerpts and expandable full abstracts. The example
question only fills the input; it does not submit a search. All search settings
and feedback behavior are unchanged.
Read abstracts and leave feedback inline; read-only Search details appear below
the papers. API transmission is disclosed beside Search, and cache/fallback
states remain visible. An empty or failed replacement search preserves the last
successful result. No publication links or new feedback actions were added.
Opening the app prepares the local model and checks access without paid inference.

The interface immediately before the journal/library design is saved byte-for-byte
at `results/journal_frontend_v1/previous/app.py`. Its prior frontend tests and README
are saved beside it. To restore that interface, copy that `app.py` over the main
`TREC-COVID/app.py` and restart Streamlit; the search backend does not need to change.
The design uses local font assets and makes no font-CDN requests at runtime.

### Preserved research interface

The previous `app.py` is saved byte-for-byte as `app_lab.py`, with its full model
menu, comparison views and backend controls. It is separate from the main app:

```sh
SciFact/.venv/bin/python -m streamlit run TREC-COVID/app_lab.py --server.address=127.0.0.1 --server.port=8504 --server.headless=true --browser.gatherUsageStats=false --server.fileWatcherType=none
```

The original source/docs/tests snapshot and frontend verification are under
`results/frontend_cleanup_v1/`. Legacy interface tests target `app_lab.py`;
`test_fixed_frontend.py` covers the fixed public interface. Existing models,
indexes, saved rankings and historical evaluations have not changed. A frontend
code change can invalidate earlier result-cache entries under the existing cache
rules; it does not change the search recipe or overwrite stored rankings.

The following version-menu and comparison descriptions apply to the preserved
research interface. The original TF-IDF and other versions remain available there. The menu also
offers semantic/hybrid retrieval, Rocchio variants, BM25, log TF + stemming, log TF only, and stemmed TF-IDF with
stop-word filtering, plus **Ettin-32M**, **Ettin-32M + BM25 fusion (75% / 25%)**,
**Ettin-68M** and **Ettin-68M + BM25 fusion (75% / 25%)**.
It also offers **Ettin-68M + BM25 + Nemotron (free)** as a separate option.
**BM25 + MiniLM + Haiku (top 20)** is another separate option: evaluated
title/abstract BM25 retrieves100 papers from PostgreSQL-built assets, the pinned
MiniLM reranks100, and direct Claude Haiku5.5 reorders only the top20. MiniLM
ranks21–100 remain unchanged. This preserved original remains available alongside
the early unique-papers default; its models, settings and saved evaluations are unchanged.
Streamlit's MiniLM worker uses batch size8, based on the separate50-query and
counterbalanced benchmark in `results/minilm_batch_sizes_v1/`. Model weights,
float32 precision,512-token limit and100 candidates are unchanged. Recorded
rankings matched16; scores may differ by approximately0.000002. Standalone
`QualitySearch()` and `MiniLM()` defaults remain16 for existing experiments.
MiniLM is loaded lazily and warmed with two local requests, with no paid Claude calls
during preparation. Preparation also checks model access with a metadata GET.
A Search click sends the query and20 titles/abstracts to
Anthropic using the private ignored `.env.claude` key. It uses the evaluated
clearer relevance prompt from `haiku_relevance_prompt.py`, the same schema,
disabled thinking and1024 output-token limit; validation permits
one corrective retry, then retains the entire MiniLM ranking on failure. API,
key, token-budget and availability errors also produce a labeled MiniLM fallback.
The UI displays estimated token-based cost and timing, not an LLM confidence.
Conservative reservations cap a search at$0.02 and a running engine at$0.50;
reservations remain charged against that app cap even after successful or
interrupted calls. Restarting the engine resets this in-memory cap. Provider
billing is authoritative. Compare shares one base search and Haiku pass and adds
no paid requests. Unrelated reruns reuse the displayed result without calling
Claude. Live arbitrary queries use hash-derived opaque-ID shuffling, not dataset
queryID lookup or saved evaluation answers; generative output may differ from
recorded benchmarks. See `results/haiku_streamlit_v1/` for UI and live verification.
The original prompt remains in `run_gemma_top20_pilot.py`, and both50-query
prompt evaluations remain saved. The clearer-prompt run scored nDCG@10=0.8730,
MRR@10=1.0000 and Recall@100=0.1230; the original scored0.8763,0.9800 and0.1230.
The previous live integration is backed up under `results/haiku_clearer_prompt_streamlit_v1/`.
The Haiku client reuses one Requests connection pool while its engine is running.
Successful model-access checks are cached for five minutes; expiry, a changed key,
or authentication rejection requires a fresh check. Failed checks are never cached.
Closing the engine closes the pool. Token counting still runs before every paid
attempt; TLS verification, request bodies, validation, retry limits and spending
reservations remain unchanged. There are no automatic transport retries or redirects.
This caches access metadata, not search results. Transport verification and the
previous client are saved under `results/haiku_connection_reuse_v1/`.
Additional experimental versions are labeled exploratory.
The Streamlit app now caches complete successful search responses on disk in
`.cache/search_results.sqlite3` (ignored by Git). Identical trimmed query text,
search version, result count, Compare setting and backend switches reuse the
saved result. Cache hits skip retrieval, neural scoring and LLM calls. A small
PostgreSQL manifest check still verifies the dataset version where applicable.
The cache has no time expiry and survives app restarts. Code/configuration and
model/index/corpus asset signatures, active Haiku prompt/model/API version,
MiniLM batch size and PostgreSQL dataset identity participate in invalidation.
It retains at most100 entries and16MiB of serialized result data, removing least
recently used entries first; SQLite is capped at32MiB including overhead. Larger
responses are returned normally without storage. Errors and LLM fallbacks are
never stored. Unavailable cache storage falls back to normal search.
Cache hits preserve the original ranking, including any weaknesses; they do not
improve its relevance. The UI labels saved results and their original API costs
and timers, while reporting the new cache-read request time and zero new API
charge. Normal and Compare results are separate cache entries. The existing
uncached search classes and evaluation scripts remain available; use them for
independent LLM consistency experiments. See `results/complete_result_cache_v1/`.
The app returns 5, 10 or 20 paper titles, original IDs, the correct model-specific
score label and expandable abstracts. Missing abstracts are labeled as absent.
Each displayed paper also has **Useful** / **Not useful** buttons, including in
Compare columns and cached responses. Feedback is saved locally in the ignored
`.feedback/usefulness.sqlite3` database with the actual displayed query, paper ID,
UTC timestamp, anonymous browser-session ID, selected search version, displayed
column/model, rank, result-context hash and cache provenance. The current vote
is highlighted; changing it appends a new event, while consecutive identical
votes and ordinary reruns do not add duplicates. The latest vote for a query/paper
is shared across comparison columns in that session. Anonymous session IDs are
not permanent user identities, so future training must review/deduplicate events.
Feedback persists across app restarts, independently of the evictable result
cache. Feedback clicks skip model preparation and do not rerun search or call an
LLM. Storage failures show a feedback-specific message while preserving results
and the last saved vote. No labels are added automatically, no model is trained,
and official qrels, ranking settings and saved evaluations are never modified.
See `results/usefulness_feedback_v1/` for storage/UI verification.
BM25 scores and cosine similarities have different scales; neither is accuracy.

The Nemotron option reorders the top 20 of the 75% Ettin-68M / 25% BM25 fusion.
**Compare versions** shows that original fusion alongside Nemotron using one
shared base search. Preparing the model makes no API calls; only a submitted
Nemotron search can contact OpenRouter. Other search choices never call it.
The query and top-20 titles/abstracts are sent to the fixed
`nvidia/nemotron-3.5-super-vl:free` endpoint. The local key stays in ignored
`.env.openrouter` and is never displayed by the app.

Each search verifies zero token pricing and free quota for one call plus a
reserved corrective retry. Requests enforce zero maximum prices, disable
provider/model fallbacks and use structured JSON. Application code validates
exact ID membership and uniqueness, permits one corrective retry, then keeps
the entire original ranking if invalid. Missing credentials, insufficient quota
or service/transport problems also show the original ranking with an explicit
fallback notice. There is no automatic credit purchase or paid-model switch.
Fewer than 20 candidates skip the API. Original ranks 21–100 are unchanged.

Nemotron returns an order, not a numerical relevance score; successful results
are labeled accordingly. Fallback retains the original fusion's RRF scores.
Arbitrary live queries use a deterministic query-text hash for opaque ID labels
rather than depending on dataset query IDs. This differs from the evaluation's
query-ID label seed; live orders can also vary with API behavior, so exact saved
rankings are not guaranteed. The model, prompt, decoding parameters, candidate
pipeline and validation/retry/fallback policy remain the evaluated choices.
The complete exploratory evaluation is in
`results/ndcg_improvement/nemotron_single_full_v1/`; UI integration checks and
the previous app snapshot are in `results/nemotron_streamlit/`.

The four Ettin options use the evaluated newer title/abstract BM25 top 100 and
PostgreSQL paper records. Ettin runs in the separate `.venv-ettin32` worker using
the pinned local model, MPS, float32 and 512-token inputs. The 32M model uses batch
8; the 68M model uses its tested batch 4. Standalone and fusion choices for each
model share one warmed worker while the server runs; 68M loads only when selected.
**Compare versions** shows the selected model alone and its fixed
75% Ettin / 25% BM25 rank fusion side by side using one
shared scoring pass. Changing the displayed count does not reduce the 100-paper
reranking depth. Rank movements are labeled from BM25 rather than hybrid.

The 68M experiment averaged about 6.4 seconds per complete warmed request on this
Mac versus about 2.4 seconds for the matched 32M run. These are exploratory
50-query measurements, excluding preparation and browser rendering, not promises
for a particular live query. Results and latency are saved under
`results/ndcg_improvement/ettin68_full_v1/`. Its Streamlit integration is additive
in `streamlit_ettin68_engine.py`; the prior app is saved in
`results/ettin68_streamlit/app_before_ettin68.py` and verification is in the same folder.

The legacy backend switches do not alter these evaluated routes; PostgreSQL
and the separate newer BM25 are required. Original TF-IDF, all
previous choices and existing comparison behavior remain available. The prior
interface is saved under `results/interface_before_ettin/`, and integration checks
are recorded under `results/ettin_streamlit/`. Existing model assets, indexes and
evaluation results are preserved.

Normal BM25, semantic, hybrid and TinyBERT search now use **PostgreSQL paper
storage** by default. Titles, abstracts and source metadata come from
`search_bench_eng31_full.lab.papers`; the local model/index assets keep doing the
ranking. Hybrid fetches its candidates in one batch before TinyBERT reads them.
This does not use PostgreSQL's OR/AND text-ranking experiment. Compare and the
other legacy versions retain their saved-file path.

Start the existing project-owned local database before using that option:

```sh
SciFact/.venv/bin/python TREC-COVID/postgres_pilot.py --start
```

Uncheck **Use PostgreSQL paper storage** to use the original file-backed search.
Database failures are shown explicitly; the app does not silently change stores.
The database uses a private Unix socket, with TCP disabled. One small persistent
worker in `.venv-postgres` keeps a read-only connection; the app's original Python
environment has no new package dependency. Each search uses one consistent read
snapshot and fetches only its needed records. Changes to paper rows invalidate
the verified corpus revision, so matching indexes must be verified before reuse.
The original corpus and models remain saved for reproduction and fallback.

Storage integration checks and measurements are under `results/postgres_storage`.

### PostgreSQL is also the index-building source

The current indexed BM25, semantic, hybrid and TinyBERT routes now use a separate
BM25/semantic bundle rebuilt directly from `lab.papers`, under
`data/index/postgres_built_v1/`. BM25 is fitted anew using its original tokenizer
and scoring recipe; semantic embeddings are re-encoded with the same pretrained
encoder and 256-record batches. Neither build reads the original corpus or uses
the old index/model as an input. TinyBERT is a pretrained reranker and is not
retrained as part of this change.

The database records have their own canonical SHA-256 fingerprint, separate from
the historical import-file checksum. Builds stream `source_row`-ordered records
from repeatable-read snapshots, verify every record against that fingerprint,
and record the same dataset revision and paper-ID order. Normal database-built
search checks that database identity against the build manifests. Its active
path does not open the original corpus, original BM25 model or original indexes.
Local index arrays and pretrained model files remain necessary.

The original file-built indexes and all earlier experiments remain available.
Unchecking PostgreSQL storage selects the preserved file-backed route. Selecting
the original BM25 implementation or Compare also retains the historical
file-built indexes. Each result identifies its paper store and index build source.
Changing database papers invalidates verification; it does not silently update
indexes. This remains a fixed-corpus lab, not an automatic incremental indexing
service.

Evidence is under `results/postgres_index_build/`: build provenance, artifact
comparisons, all-query quality/latency checks and a test that denies original
corpus/index/model access in the app and its child workers. The builders and
bundle finalizer refuse to replace an existing build.

To reproduce in a fresh build location after the project database is ready:

```sh
TREC-COVID/.venv-postgres/bin/python TREC-COVID/prepare_postgres_index_source.py
SciFact/.venv/bin/python TREC-COVID/build_postgres_indexes.py bm25
TREC-COVID/.venv-semantic/bin/python TREC-COVID/build_postgres_indexes.py semantic
SciFact/.venv/bin/python TREC-COVID/finalize_postgres_indexes.py
SciFact/.venv/bin/python TREC-COVID/verify_database_indexes.py --store postgres
```

The live app retains models on first use through a Streamlit resource cache.
Changing a query or switching search versions does not unload the BM25 index.
One persistent worker retains the pretrained encoder, semantic index and TinyBERT.
Models are retained after initialization. Lexical versions share
the same paper records, Rocchio versions share the original TF-IDF base, and
supported arrays use read-only memory mapping to reduce memory pressure.
Closing a browser tab leaves resources ready while the server stays running;
stopping/restarting Streamlit clears them. Changed artifacts trigger validation
before reuse, and a stopped neural worker reloads on the next uncached request.

Selecting normal BM25, semantic, hybrid or TinyBERT search automatically prepares
that selected method before the Search form is shown. The app displays
**Preparing selected search…**, then **Ready**. Preparation runs two internal
requests: a loading pass, followed by one different practice query to exercise
the first follow-up path. It uses the same corpus, candidate depths and scoring;
it does not train models or consult relevance judgments. Both internal rankings
are discarded, and their semantic/normal TinyBERT query caches are cleared.

Preparation is reused across tabs while the same selected resources stay valid.
Changed resource signatures or a stopped/restarted neural worker trigger another
preparation. Failures never mark the method ready and can be retried. Compare
retains its original path and cache; legacy TF-IDF/feedback methods keep their
existing first-use loading. Only the selected normal method is prepared, not
every version at server startup. The preparation caption reports total time and
the extra practice-query time separately from subsequent actual search requests.
Warm-up cannot prevent later OS memory eviction or all latency spikes.
See [warm-up timing and unchanged-result checks](../diagnostics/eng32/warmup/REPORT.md).

Normal search is the default: choose a version and click **Search** to see its
results. Check **Compare versions** before searching to display the existing
comparison columns. Normal hybrid and TinyBERT skip the extra BM25-feedback search;
both still run BM25 and semantic retrieval, and TinyBERT still reranks 100 hybrid
candidates. Normal Rocchio runs its required feedback passes without searching
the other Rocchio versions. No model settings or candidate depths change.

**Use inverted-index BM25** is checked by default for normal BM25, hybrid and
TinyBERT searches. It uses a separate corpus-wide postings index with the original
float64 term contributions and query-token accumulation order. Uncheck it to use
the saved original BM25 implementation. Compare mode and the feedback versions
continue using the original implementation. The result caption records which
backend was actually used. Changing backends invalidates the normal TinyBERT cache;
comparison results retain their separate cache.

Build the additional index once, without replacing the original model:

```sh
SciFact/.venv/bin/python TREC-COVID/build_inverted_bm25.py
```

The builder refuses to overwrite an existing `data/index/bm25_inverted` directory.
It derives postings from the saved original BM25 model without refitting IDF.
See [exactness checks and normal-search timings](../diagnostics/eng32/inverted_bm25/REPORT.md).

The main timer reports the current request, including any loading within that
request, but excludes prior preparation and browser painting. Component timings remain scoring
measurements and may come from cached results. Original ranking implementations,
saved models and evaluation reports remain separate from the UI adapters.
See [normal versus comparison timing and ranking checks](../diagnostics/eng32/search_modes/REPORT.md).

With **Compare versions** checked, choose **Original TF-IDF + Rocchio — exploratory** for side-by-side original and
expanded-query rankings. The app shows added terms, their weights and the five
first-pass feedback papers. It uses the frozen Rocchio settings (up to 20 extra
terms, alpha 1, beta 0.5) and the saved original index. No relevance labels are
used for feedback. See [the Rocchio findings](results/rocchio/REPORT.md).

Choose **Filtered Rocchio** with **Compare versions** checked for original TF-IDF, original
Rocchio and filtered Rocchio in three columns. Both expansion term lists, shared
feedback papers and words excluded from feedback are visible. The filtered
version uses the saved English stop-word list, removes single-letter fragments
from feedback and uses beta 0.2. All three searches share one original index.
See [the filtered Rocchio findings](results/rocchio_filtered/FINDINGS.md).

Choose **BM25 + Rocchio-style feedback** with **Compare versions** checked for original and expanded
BM25 rankings side by side. Inspect added terms, fractional feedback weights and
the first-pass papers. The evaluated top-5/top-20/20%-feedback settings are used
for any entered query. A separate 5 MB fitted TF-IDF transform vectorizes only
those feedback papers, avoiding a second large index in memory. Its terms and
weights were checked against all 50 saved experiment traces. Initial BM25 loading
can take tens of seconds; subsequent searches reuse that model. See
[the BM25 feedback findings](results/bm25_rocchio/FINDINGS.md).

Choose **Semantic search — exploratory** for standalone learned-embedding search.
Choose **Hybrid retrieval** with **Compare versions** checked for four columns: original BM25,
BM25 with Rocchio-style feedback, semantic search and hybrid retrieval. Inspect
the RRF table to see each hybrid paper's rank in the top-1,000 candidate lists.
Hybrid uses equal-weight RRF with k=60 over plain BM25 and semantic candidates.
BM25 feedback terms and papers are available in a separate expander.

Semantic inference runs offline in `TREC-COVID/.venv-semantic` using the evaluated
static retrieval checkpoint and exact full-corpus index. The worker and BM25
index remain loaded across different queries after their first use. The last semantic candidate list is
cached with asset/source fingerprints, so changing 5/10/20 displayed results
does not change fusion depth or rerun semantic inference. Component timers exclude loading;
the main request timer includes it. Cached component timings and shared BM25 passes are labeled. See
[the semantic/hybrid findings](results/semantic_hybrid/FINDINGS.md).

Choose **Hybrid + TinyBERT** with **Compare versions** checked for original BM25, BM25 with
Rocchio-style feedback, hybrid and hybrid+TinyBERT columns. The same top100 hybrid
candidates are reranked even when only 5/10/20 are displayed. Each neural result
shows its original hybrid position; the rank-change expander lists all candidate
IDs, old/new ranks, movement, raw logit and paper-text truncation flag.

TinyBERT runs offline in the persistent neural environment while the BM25 index
remains available. It uses the evaluated CPU/float32/batch16 checkpoint and512-token pair
limit. Cached last-query comparisons are keyed by source/model/index fingerprints;
changing the display count does not reretrieve or rerank fewer candidates.
Scores are raw relevance logits, not correctness probabilities. See
[the neural reranking findings](results/tinybert_rerank/FINDINGS.md).

The loader verifies saved model/corpus checksums and retains each model after
first use. Switching back to a previously used version restores its cached object;
initial model loading can still take several seconds. The result caption records
the version used and the current request time, including loading and comparison
work. No model is refitted and no relevance evaluation runs in the interface.
The SciFact and Country Search apps remain separate; Country Search is unchanged.

## Current results

The fixed evaluation and the exploratory lexical, feedback, semantic/hybrid and neural
experiments are complete. Read [the original short summary](results/SUMMARY.md),
[fixed comparison](results/evaluation/REPORT.md) and
[exploratory findings](results/exploratory/REPORT.md).

The SciFact-selected improved TF-IDF did not transfer: nDCG@10 changed from 0.3992
to 0.3117. BM25 scored 0.5755; later BM25 with feedback scored 0.6083 and hybrid
scored 0.6255. Hybrid + TinyBERT scored 0.6841, with higher observed nDCG/MRR;
feedback retains the best observed Recall@100. These later variants reuse the same 50 queries
and are not another independent final test. Original models/results remain preserved.

Use [the search CLI and reproduction instructions](REPRODUCING.md),
[leaderboard](results/leaderboard.tsv), [actual failure examples](results/examples.json)
and [suggested Linear comments](results/LINEAR_UPDATES.md). No Linear writes or
external messages were made. Review/hand-over acceptance is still separate.

## Earlier preparation stages

Both **full-corpus indexes are now built and verified**, each covering all
171,332 papers. See the [full-build report](results/full_index_build/REPORT.md).
Baseline fitting took 17.6 seconds; improved fitting took 10.8 minutes. Peak
process RSS during build/verification was about 1.13/1.10 GiB respectively.
The build report records the pre-evaluation stage; the current results above
supersede its historical statement that test queries had not yet been evaluated.

The matched BEIR archive has been downloaded and inspected. A subsequent
[sample pipeline/resource check](results/pipeline_check/REPORT.md) passed for both
fixed configurations on 2,000 and 10,000 papers before the full build. Those sample
reports describe that earlier stage; the full-build report records current state.
The planned comparison
remains original TF-IDF versus log TF + English Snowball stemming. SciFact and
Country Search remain separate.

## Files

| File | Role | Records |
| --- | --- | ---: |
| `data/raw/corpus.jsonl` | Paper IDs, titles, supplied text and metadata | 171,332 |
| `data/raw/queries.jsonl` | Query IDs, search text and optional metadata | 50 |
| `data/raw/qrels/test.tsv` | Query ID, paper ID and supplied relevance label | 66,336 |

`data/downloads/trec-covid.zip` is the unchanged source archive. Its MD5 matches
BEIR's published `ce62140cb23feb9becf6270d0d1fe6d1`. The download is 70.4 MiB;
the corpus JSONL alone is 221,370,065 bytes. SHA-256 hashes, byte counts and the
source URL are in `results/download_manifest.json`. Extraction used an explicit
three-file allowlist, not arbitrary paths from the archive.

## How the IDs connect: weather example

The actual query record has `_id` `2` and `text`:

> how does the coronavirus respond to changes in the weather

One actual qrel row is:

```text
query-id    corpus-id    score
2           01goni72     2
```

This joins query `_id=2` to corpus paper `_id=01goni72`. The paper's actual title is:

> Association between climate variables and global transmission oF SARS-CoV-2

The supplied score 2 means fully relevant to this query. It is an assessor label,
not a retrieval rank, cosine score, probability, or scientific truth assessment.
The paper's supplied text concerns associations between weather variables and
SARS-CoV-2 transmission/mortality.

Two more actual qrel links for the same query:

| Paper ID | Supplied grade | Paper title |
| --- | ---: | --- |
| `0oqcx0az` | 1: partially relevant | The complex associations of climate variability with seasonal influenza A and B virus transmission in subtropical Shanghai, China |
| `01yc7lzk` | 0: not relevant | Bayesian Analysis for Inference of an Emerging Epidemic: Citrus Canker in Urban Landscapes |

These are the dataset's labels, not new judgments made by our code. The partial
example concerns weather and influenza, rather than the coronavirus directly.
The grade-0 example concerns an epidemic in citrus plants. Label interpretations
come from the TREC-COVID definition; explanations of topical differences come
from inspecting the linked titles and text.

Query 2 has 1,251 assessed pairs: 243 grade 2, 71 grade 1, and 937 grade 0.
Therefore it has 314 supplied relevant papers under the planned grade >= 1 rule.
No retrieval was needed to count these labels. Recall@100 for this query can
reach at most 100/314, about 0.3185. This is a theoretical ceiling, not an observed
model score.

`results/linked_examples.json` preserves six linked records: the first 2/1/0
qrel examples for queries 1 and 2 in source-file order, including actual corpus
records. Example choice was independent of search results.

## Inspection findings

- All 171,332 corpus IDs and 50 query IDs are unique nonempty strings.
- All qrel IDs reference existing query and corpus records; no duplicate pairs.
- Qrel row counts: grade 2 = 14,217; grade 1 = 10,456; grade 0 = 41,661;
  explicit unjudged sentinel -1 = 2. There are 66,334 assessed rows.
- NIST's qrels format defines -1 as unjudged. These rows are (query 38,
  paper `9hbib8b3`) and (query 50, paper `svo94kuo`). Keep the raw file unchanged.
  The future evaluator should omit these entries from its nonnegative assessment
  map while keeping returned unjudged papers in the ranking with zero credit.
  Do not silently turn -1 into a judged grade 0 or negative gain.
- 7 title fields and 42,140 text fields are empty. One paper, `ivoyalxq`, has
  neither title nor text; no qrel row references it. Preserve all corpus records,
  explicitly allowing empty vectors later rather than dropping papers silently.
- All 50 queries have more than 100 supplied relevant papers (range 111–1,266).
  Uncapped Recall@100 cannot reach 1 for these queries.
- Use query `text` as the search input. Keep `metadata.query` and
  `metadata.narrative` as supplied metadata, without silently concatenating them.
- Labels are specific to a query-paper pair. One paper may have different labels
  for different queries; absent pairs are unjudged, not confirmed nonrelevant.

## Reproduce inspection

From the workspace root, with the downloaded archive present:

```sh
SciFact/.venv/bin/python TREC-COVID/inspect_data.py
```

The inspector validates existing raw files against the archive and refuses to
replace mismatched content. It writes inspection reports, not search models.
`results/data_validation.json` records full checks; `query_judgment_counts.tsv`
records label counts and theoretical recall ceilings for all 50 queries.

Next: review the completed findings and decide how to obtain independent evidence
before adopting an exploratory model. No further automatic tuning is planned.

Sources: [BEIR](https://github.com/beir-cellar/beir),
[TREC-COVID label definitions](https://ir.nist.gov/covidSubmit/data.html),
[NIST qrels -1 definition](https://github.com/usnistgov/trec_eval/blob/main/formats.c).
