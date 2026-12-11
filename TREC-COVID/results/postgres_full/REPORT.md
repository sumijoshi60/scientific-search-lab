# ENG-31: full TREC-COVID PostgreSQL OR/AND vs indexed BM25

## Result

The full corpus is loaded in a separate PostgreSQL database. Broader OR is the
main PostgreSQL experiment and strict AND is retained over the same index.
**Our existing indexed BM25 has the best observed quality across all three metrics.**
It is also much faster than this broad-OR PostgreSQL configuration. AND is faster
than BM25, but excludes all papers for 16 queries and has lower overall quality.
The current Streamlit defaults were not replaced by either experimental backend.

## Quality: all 50 queries

| Method | nDCG@10 | Recall@100 | MRR@10 | Queries with no results |
| --- | ---: | ---: | ---: | ---: |
| PostgreSQL OR (main experiment) | 0.1091 | 0.0239 | 0.2412 | 0 |
| PostgreSQL AND (comparison) | 0.2701 | 0.0277 | 0.4819 | 16 |
| Existing indexed BM25 | 0.5755 | 0.0937 | 0.7580 | 0 |

These are macro averages over all 50 topics, including zeros. The existing
`ir_measures` evaluation uses pytrec_eval for nDCG/Recall and the msmarco provider
for reciprocal rank. Every value and aggregate passed the existing independent
arithmetic checks. nDCG retains the project's linear grade/log2 gain convention;
Recall/MRR use supplied grades >=1. The two -1 assessment rows remain unjudged and
were omitted from assessment maps; returned unjudged papers retain rank positions
and receive zero evaluation credit. No labels were used to build or tune queries.

BM25 exactly reproduced its saved top-100 paper IDs and scores for every query,
and its metrics exactly reproduce the previous baseline. OR and AND are different
retrieval configurations, so their scores/order were evaluated, not forced to
match BM25. Rankings of all three methods remained identical across three rounds.

## Speed: top 100 with titles and abstracts

| Method | Median client time | p95 client time | Slowest | Below 1.5 seconds |
| --- | ---: | ---: | ---: | ---: |
| PostgreSQL OR (main experiment) | 918.04 ms | 2109.30 ms | 3633.05 ms | 135/150 |
| PostgreSQL AND (comparison) | 2.69 ms | 11.86 ms | 36.24 ms | 150/150 |
| Existing indexed BM25 | 58.98 ms | 64.16 ms | 194.73 ms | 150/150 |

Each method ran serially on the same Mac, with one excluded warm-up and three
numeric-ID-order passes over the same 50 queries (150 timings per method).
The main timer includes query processing, scoring, top-100 selection, title/abstract
fetch and Python result assembly. PostgreSQL reused a native local-socket connection;
BM25 reused its in-memory/read-only-mapped inverted index. No per-query psql process
startup or model reloading is included. Initial connection/model load, warm-up,
disk output, quality evaluation, candidate counting and EXPLAIN runs are separate.
These are retrieval API times, not Streamlit/browser form timings from ENG-32.

### PostgreSQL server timings, measured separately

| Method | Median executor time | Median planning + executor | Median matching candidates |
| --- | ---: | ---: | ---: |
| PostgreSQL OR (main experiment) | 913.16 ms | 913.29 ms | 82339.5 |
| PostgreSQL AND (comparison) | 2.12 ms | 2.17 ms | 6 |

These are 50 separate EXPLAIN ANALYZE requests per PostgreSQL method, after the
client timing passes. They have instrumentation overhead and exclude response
transfer and Python work. They should not be subtracted from the client table as
if they were components of the same request. Broad OR spends most of its time
inside database matching/ranking; connection startup is not its bottleneck here.
No index was forced with planner switches. Raw plans and candidate counts are saved.

## Why broad OR performed worse in this configuration

Candidate inclusion and top-100 ranking are separate. We directly checked all
50 topics: **every paper matching AND also qualifies for OR**. OR therefore did
not lose papers from the full candidate set. However, its additional weak matches
can displace relevant papers from the selected top 100, so Recall@100 can fall.

This PostgreSQL experiment uses default `ts_rank_cd` with normalization 0, no
collection-wide rarity weighting and no document-length normalization. Broad
matching can reward frequent generic words in long documents. Our frozen BM25
uses word rarity, term-frequency saturation and document-length normalization.
The English PostgreSQL stemming/parser also differs from BM25's analyzer.
These are backend/configuration comparisons, not proof that the database itself
cannot support a better retrieval design. No post-result adjustments were made.

Both PostgreSQL versions use the same named ranking function and settings, but
their different tsquery operators also affect cover-density scoring. This is
not a pure candidate filter with guaranteed identical scores for shared papers.

### Real example: ACE inhibitors (topic 20)

Query: “are patients taking Angiotensin-converting enzyme inhibitors (ACE) at increased risk for COVID-19?”

- OR considered 110,931 papers. Its first
  paper was `1vimqhdp`, **36th International Symposium on Intensive Care and Emergency Medicine: Brussels, Belgium. 15-18 March 2016**. Its indexed query
  matches included “patient” 178 times
  and “risk” 15 times, while ACE/angiotensin
  were absent among its matching lexemes. The paper is unjudged for this topic
  and gets no evaluation credit; that is not a new assessor verdict of irrelevance.
- BM25's first paper, `53107z56`, **A consensus statement on the use of angiotensin receptor blockers and angiotensin converting enzyme inhibitors in relation to COVID-19 (corona virus disease 2019)**, has supplied
  grade 2 (fully relevant). Topic nDCG@10 was
  0.934 for BM25 versus
  0.401 for broad OR.

### Why strict AND is not the replacement either

AND has a median of only 6
matching papers and returns no results for 16/50 queries. Topic 48 asks about
reopening schools; AND returns none, while BM25's first paper, **
COVID-19 and the re-opening of schools: a policy maker’s dilemma**, has supplied grade 2.
Requiring every surviving question word excludes useful papers using different
wording. AND nevertheless beat BM25's nDCG on
12/50 topics, so the aggregate result
does not mean it loses on every question. Detailed gains/drops are saved.

## Full build and resources

- Database: `search_bench_eng31_full`, distinct from the retained 1,000-paper pilot.
- All 171,332 original records were imported, including
  7 empty titles and 42,140 empty abstracts.
  Five English search vectors are empty; their paper rows remain present.
- Every imported ID/title/abstract was streamed back and compared with the raw
  source. The source archive-member SHA-256 was verified. No truncation, sample
  substitution, paper filtering or query-metadata concatenation was used.
- Import and English vectorization: 35.83 s;
  GIN build: 6.72 s. One stored vector and GIN
  index support both OR and AND; the corpus is not duplicated for each rule.
- Database size after build: 457.7 MiB, including
  table/index storage 449.9 MiB; GIN alone is
  65.5 MiB. These sizes overlap and must not be added.
  Cluster WAL/system databases, installed binaries and the pilot are additional.
- Existing local configuration retained: 128 MB shared buffers, 8 MB work_mem,
  64 MB maintenance_work_mem, 10 max connections, no parallel query gather workers,
  JIT off. Native private Unix socket only; no TCP/cloud/login service added.
- Highest sampled summed server-process RSS during build:
  397.1 MiB. Shared pages may be counted
  more than once, and 0.5-second sampling can miss transient peaks. This is not
  unique physical RAM or a memory ceiling. The resource settings are not hard caps.

## Validation, interpretation and limits

The three live-database tests passed normalized OR/AND behavior, duplicate words,
Unicode, punctuation, stopwords, empty/unknown input, safe raw-query handling,
unchanged full corpus counts, stable top-10/top-100 prefixes and deterministic
ties. All saved ranks reproduced across rounds, and the pilot still contains
its original 1,000 papers. Previous files were hashed: 854 unchanged.
Existing apps, frozen models, prior evaluations, SciFact and Country Search were
not edited or restarted. The Python adapter is in a separate `.venv-postgres`.

These 50 topics have been reused throughout the project, so this is an exploratory
backend/configuration comparison, not a fresh independent final test. Fixed
English processing, OR/AND rules and rank normalization were recorded before
evaluation. No relevance tuning followed these results. Timings are one local
serial workload with OS caches unflushed and no simulated concurrent users or
neural search workload. Hardware/order/system load can affect them; no production
latency guarantee or statistical significance claim is made.

The measured outcome supports keeping the existing BM25 as the current keyword
backend. OR remains the default for the separate PostgreSQL experiment, and AND
is retained for comparison; neither was silently deployed into Streamlit.
Further PostgreSQL ranking changes would be a separate experiment to discuss first.

## Try the saved PostgreSQL versions

From the workspace root, with the owned local cluster running:

```sh
TREC-COVID/.venv-postgres/bin/python TREC-COVID/search_postgres.py "dexamethasone treatment" --mode or
TREC-COVID/.venv-postgres/bin/python TREC-COVID/search_postgres.py "dexamethasone treatment" --mode and
```

`SciFact/.venv/bin/python TREC-COVID/postgres_pilot.py --start` starts the owned
cluster if needed. `--stop` stops that ENG-31 cluster, including both new lab
databases, without deleting their data. It does not control the search apps.

Build: `TREC-COVID/.venv-postgres/bin/python TREC-COVID/build_postgres_full.py`.
The builder refuses to
replace an existing full database. The benchmark refuses existing method folders.
Use separately named runs for reproduction rather than overwriting this evidence.

## Evidence

`protocol.json`, source/driver locks, `build.json`, `tests.log`, saved rankings,
`*/retrieval.json`, `*/server_plans.json`, `*/summary.json`, `*/per_query.tsv`,
`evaluation.json`, `matching_validation.json`, `examples.json` and
`preservation_check.json` contain the measurements and checks. No Linear update,
GitHub push, full-app integration or automatic ranking tuning was performed.

References: [PostgreSQL text-search ranking and normalization](https://www.postgresql.org/docs/18/textsearch-controls.html),
[text-search query operators](https://www.postgresql.org/docs/18/functions-textsearch.html).
