# TREC-COVID: download and record inspection

## Open the Streamlit search app

From the workspace root:

```sh
SciFact/.venv/bin/python -m streamlit run TREC-COVID/app.py --server.address=127.0.0.1 --server.port=8503 --server.headless=true --browser.gatherUsageStats=false --server.fileWatcherType=none
```

Open http://127.0.0.1:8503. Original TF-IDF is selected initially. The menu also
offers semantic/hybrid retrieval, Rocchio variants, BM25, log TF + stemming, log TF only, and stemmed TF-IDF with
stop-word filtering. Additional experimental versions are labeled exploratory.
The app returns 5, 10 or 20 paper titles, original IDs, the correct model-specific
score label and expandable abstracts. Missing abstracts are labeled as absent.
BM25 scores and cosine similarities have different scales; neither is accuracy.

Choose **Original TF-IDF + Rocchio — exploratory** for side-by-side original and
expanded-query rankings. The app shows added terms, their weights and the five
first-pass feedback papers. It uses the frozen Rocchio settings (up to 20 extra
terms, alpha 1, beta 0.5) and the saved original index. No relevance labels are
used for feedback. See [the Rocchio findings](results/rocchio/REPORT.md).

Choose **Filtered Rocchio — compare all three** for original TF-IDF, original
Rocchio and filtered Rocchio in three columns. Both expansion term lists, shared
feedback papers and words excluded from feedback are visible. The filtered
version uses the saved English stop-word list, removes single-letter fragments
from feedback and uses beta 0.2. All three searches share one original index.
See [the filtered Rocchio findings](results/rocchio_filtered/FINDINGS.md).

Choose **BM25 + Rocchio-style feedback — compare BM25** for original and expanded
BM25 rankings side by side. Inspect added terms, fractional feedback weights and
the first-pass papers. The evaluated top-5/top-20/20%-feedback settings are used
for any entered query. A separate 5 MB fitted TF-IDF transform vectorizes only
those feedback papers, avoiding a second large index in memory. Its terms and
weights were checked against all 50 saved experiment traces. Initial BM25 loading
can take tens of seconds; subsequent searches reuse that model. See
[the BM25 feedback findings](results/bm25_rocchio/FINDINGS.md).

Choose **Semantic search — exploratory** for standalone learned-embedding search.
Choose **Hybrid retrieval — compare all four** for four columns: original BM25,
BM25 with Rocchio-style feedback, semantic search and hybrid retrieval. Inspect
the RRF table to see each hybrid paper's rank in the top-1,000 candidate lists.
Hybrid uses equal-weight RRF with k=60 over plain BM25 and semantic candidates.
BM25 feedback terms and papers are available in a separate expander.

Semantic inference runs offline in `TREC-COVID/.venv-semantic` using the evaluated
static retrieval checkpoint and exact full-corpus index. A different query can
take tens of seconds because the semantic worker finishes before BM25 loads.
Only one large index is active at a time. The last semantic candidate list is
cached with asset/source fingerprints, so changing 5/10/20 displayed results
does not change fusion depth or rerun semantic inference. Timers exclude loading;
cached semantic timings and shared BM25 passes are labeled. See
[the semantic/hybrid findings](results/semantic_hybrid/FINDINGS.md).

Choose **Hybrid + TinyBERT — compare all four** for original BM25, BM25 with
Rocchio-style feedback, hybrid and hybrid+TinyBERT columns. The same top100 hybrid
candidates are reranked even when only 5/10/20 are displayed. Each neural result
shows its original hybrid position; the rank-change expander lists all candidate
IDs, old/new ranks, movement, raw logit and paper-text truncation flag.

TinyBERT runs offline in the separate neural environment after the BM25 index is
released. It uses the evaluated CPU/float32/batch16 checkpoint and512-token pair
limit. Cached last-query comparisons are keyed by source/model/index fingerprints;
changing the display count does not reretrieve or rerank fewer candidates.
Scores are raw relevance logits, not correctness probabilities. See
[the neural reranking findings](results/tinybert_rerank/FINDINGS.md).

The loader verifies saved model/corpus checksums and retains one loaded model at
a time. Switching versions releases the prior model before loading the next;
initial model loading can take several seconds. The result caption records the
version actually used and retrieval time, excluding loading. No model is refitted
and no relevance evaluation is run by the interface. SciFact and Country Search
apps remain separate and unchanged.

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
