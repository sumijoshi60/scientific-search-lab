# Scientific search results: SciFact and TREC-COVID

## Fixed comparisons, kept separate

SciFact final queries (300, 5,183 papers): original -> log TF + stemming:
nDCG@10 0.5775 -> 0.6592;
Recall@100 0.8836 -> 0.9166;
MRR@10 0.5438 -> 0.6177.
The chosen improvement helped there, but not on the TREC-COVID transfer test.

TREC-COVID: 50 packaged question texts and all 171,332 titles/abstracts. Full
indexes, fixed rankings, per-query metrics, latency, runtime/memory data and
paired uncertainty are saved. No combined cross-dataset accuracy is claimed.

| Model | Stage | nDCG@10 | Recall@100 | MRR@10 | Mean ms |
| --- | --- | ---: | ---: | ---: | ---: |
| bm25 | exploratory | 0.5755 | 0.0937 | 0.7580 | 489.1 |
| baseline | frozen | 0.3992 | 0.0804 | 0.5739 | 66.1 |
| stem_stopwords | exploratory | 0.3772 | 0.0732 | 0.5904 | 42.2 |
| improved | frozen | 0.3117 | 0.0614 | 0.5085 | 65.0 |
| log_only | exploratory | 0.3025 | 0.0563 | 0.5028 | 66.2 |

The first two TF-IDF configurations are the frozen comparison. Other rows are
exploratory after user authorization; they reuse the 50 queries and are not
independent final evidence. Original TF-IDF is the strongest tested TF-IDF variant
by nDCG here; BM25 is the strongest observed alternative, with higher retrieval
cost. Existing app defaults were not changed.

## What the evidence means

The fixed improved nDCG difference is -0.0875 (query-bootstrap
95% interval [-0.14214288596828153, -0.0365938921898245]). MRR's difference interval includes
zero. Shared relevant papers connect all 50 queries, preventing a meaningful
cluster bootstrap; query intervals depend on an independence approximation.
Exploratory selection adds further optimism and multiple-comparison limitations.

Every query has more than 100 supplied relevant papers, so our uncapped
Recall@100 cannot reach 1. Its macro theoretical ceiling is 0.2674.
Unjudged papers remain at their ranks with zero metric credit, and are not
confirmed nonrelevant. Average unjudged top-10 counts range from
1.12 to 5.70 across methods.
Judgments label historical topic-paper relevance, not present medical guidance.

Real failure: weather query 2 moves from meteorological papers to metaphorical
“weathering the storm” titles under the selected stemmed model. Query 1 has no
judged top-10 improved hit; query 3's first relevant paper is rank 11, just outside
the main cutoffs. Full examples and observed best-variant gains/regressions are
in `examples.json`; the three weakest are explained in `evaluation/REPORT.md`.

## Deliverables and next decisions

`leaderboard.tsv`, `evaluation/`, `exploratory/` and `examples.json` contain the
numeric evidence. The evaluation adapter cross-checks every library value and
mean; every saved ranking reproduces after model reload. The two raw -1 entries
are explicitly unjudged, and all original artifacts remain preserved. Eight
tests pass. Full build resources are in `full_index_build/REPORT.md`; experiment
and retrieval resources are in each model's summary.

Use `../search_index.py` to try any saved model, and `../REPRODUCING.md` for setup,
verification and fresh-run commands. Suggested Linear comments are in
`LINEAR_UPDATES.md`. Review findings before choosing a deployment model; confirm
any exploratory choice on independent data. No further automatic tuning, paid
services, deployment or external messages were performed.
