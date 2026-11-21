# Final SciFact evaluation: original and improved TF-IDF

The fixed log-TF + English Snowball stemming model improved all three aggregate
relevance metrics on the 300 official SciFact test queries. Both models searched
the full 5,183-paper corpus. Neither model was refitted or tuned during this run.

## Results

| Measurement | Original TF-IDF | Log TF + stemming | Difference |
| --- | ---: | ---: | ---: |
| nDCG@10 (primary) | 0.577451 | 0.659220 | +0.081769 |
| Recall@100 | 0.883556 | 0.916556 | +0.033000 |
| MRR@10 | 0.543823 | 0.617659 | +0.073836 |
| Queries with a judged relevant paper first | 136 / 300 | 151 / 300 | +15 |
| Queries with a judged relevant paper in top 10 | 219 / 300 | 251 / 300 | +32 |
| Queries with a judged relevant paper in top 100 | 267 / 300 | 276 / 300 | +9 |
| Mean retrieval latency | 4.249 ms | 4.449 ms | +0.200 ms |
| Median retrieval latency | 4.381 ms | 4.523 ms | +0.142 ms |
| p95 retrieval latency | 4.683 ms | 5.072 ms | +0.389 ms |

The evidence supports an overall ranking improvement on this benchmark. It does
not establish that every query improves: nDCG increased for **95 queries**, tied
for **168**, and decreased for **37**. The improved model still found no supplied
relevant paper in the top 10 for **49 queries**, or in the top 100 for **24**.
There was no preset numerical relevance pass threshold. Successful execution and
validation are separate from ranking quality.

## Paired uncertainty

These intervals are for the mean improved-minus-original difference. Both methods
use 5,000 resamples and seed 20261115. Query bootstrap resamples paired queries;
the sensitivity analysis resamples 247 groups connected by a supplied relevant
paper. Cluster means are weighted by the number of queries in sampled groups.

| Metric | Query paired 95% percentile interval | Shared-paper cluster 95% interval |
| --- | --- | --- |
| nDCG@10 | [+0.051248, +0.112069] | [+0.047971, +0.116743] |
| Recall@100 | [+0.012325, +0.055667] | [+0.009696, +0.060002] |
| MRR@10 | [+0.038751, +0.107767] | [+0.035713, +0.112806] |

The primary nDCG interval stays above zero under both methods. Secondary intervals
are descriptive and have no multiple-comparison adjustment. Shared-paper groups
do not capture every semantic dependence. These are uncertainty estimates, not a
guarantee about a different dataset or live user population.

## Split review before final scoring

The existing split and its original review checks were reproduced into temporary
storage. The split, manifest, 336 recorded pair decisions, family graph, and summary
were byte-identical to the saved artifacts; no original split artifacts changed.

- Development: 619 original train queries, used for choosing improvements.
- Final: all 300 official test query IDs, unchanged.
- Set aside: 190 original train queries, still excluded from this final evaluation.
- All 1,109 query IDs are accounted for exactly once, and roles are disjoint.
- All 339 final judgment rows refer to valid queries/papers and have grade 1.
- Every final query has at least one positive supplied judgment.
- No normalized exact duplicate crosses retained development and final groups.
- There are 59 final queries sharing a judged relevant paper with development.

The review confirms implementation consistency, not exhaustive semantic
independence. Word-overlap screening and nearest-match review can miss related
claims. Original final-query texts were inspected for overlap before model
selection; their retrieval/evaluation scores were held out. Using all corpus
documents to fit unsupervised IDF is part of the agreed retrieval protocol; query
texts and relevance judgments were not used to fit the models. Report the custom
619-query development protocol when comparing with studies using all 809 train
queries.

## Fixed evaluation rules

The selected configuration, saved model hashes, query IDs, code versions, metrics,
timing rules, confidence-interval method and seed were written to `protocol.json`
before final retrieval. Selection was based on development results, not final
scores. The user's explicit authorization is recorded; no Hritika/Dipesh approval
or Linear update is claimed.

Both models return up to 100 positive-score papers, sorted by descending cosine
and then exact-tie paper ID as a string. Unjudged papers keep their positions and
receive zero relevance credit; missing judgments do not prove irrelevance.

`ir-measures` supplies nDCG@10 and Recall@100 through pytrec_eval, and reciprocal
rank@10 through its MS MARCO provider. MRR@10 is the unweighted mean of per-query
reciprocal ranks. Recall/MRR use grade >= 1; nDCG uses supplied linear grade gain
and log2(rank + 1) discount. All 300 queries, including zero scores, count in every
macro mean. Unique evaluator order scores preserve the saved ranks; stored cosine
scores remain unchanged. Independent arithmetic agreed for every query and mean.

Both methods used an identical retrieval path for latency: query transform, sparse
scoring, top-100 selection and ID/title/abstract assembly. Token diagnostics,
model loading/fitting, evaluation and serialization are excluded. Each model had
one identical nonfinal warmup, and model execution order alternated by query.
These are single observations per query on this machine, not a robust claim about
production speed. The measured improved model was approximately 0.20 ms slower
on average.

## Real successes and regressions

These are post-hoc illustrations, not a representative sample or evidence that
one particular scoring component caused the change.

| Final query | First supplied relevant paper: original -> improved |
| --- | --- |
| 536: Hypocretin neurones induce panicprone state in rats. | 25 -> 1 |
| 1137: TNFAIP3 is a tumor suppressor in glioblastoma. | 15 -> 1 |
| 1241: The myocardial lineage develops from cardiac progenitors of mesodermal origin. | Outside top 100 -> 1 |
| 303: DMRT1 is a sex-determining gene that is epigenetically regulated by the MHM region. | 2 -> 14 |
| 820: N-terminal cleavage increases success identifying transcription start sites. | 1 -> 4 |

Query 1, "0-dimensional biomaterials show inductive properties.", is an example
where neither method retrieved a supplied relevant paper in its top 100.
No rules or parameters were changed to rescue these final queries.

## Verification and files

- All 21 existing software tests passed before final execution.
- The common retrieval path reproduced both saved development runs across all
  619 queries: exact paper IDs and scores within 1e-12.
- Each model produced 30,000 ranking rows: 100 results for each final query.
- Fresh model loads reproduced every final ranking, without refitting or tuning.
- Saved TSV scores and ranks survived an exact serialization round trip.
- All frozen input/model hashes and all 161 protected files remained unchanged.
- The original baseline, its reports, original Streamlit app and Country Search
  remain preserved. Streamlit continues to use the already selected improved model.

The entry point is `../../final_evaluation.py` relative to this report,
or `SciFact/final_evaluation.py` from the workspace root.
It refuses to overwrite an existing `results/final_test` directory.

Artifacts:

- `protocol.json`: frozen pre-score configuration, authorization and hashes.
- `split_setup_review.json`: audit checks and split limitations.
- `queries.jsonl`: exact 300 final queries.
- `baseline/` and `improved/`: rankings.tsv, per_query.tsv and summary.json.
- `paired_per_query.tsv`: all 300 paired metric differences.
- `comparison.json`: complete machine-readable results, intervals and artifact hashes.
- `worked_metric_example.json`: manual/library arithmetic agreement example.

## Linear progress

ENG-24 / 14.3: fixed configuration and test plan recorded under the user's explicit
authorization. The issue's separate named-reviewer approval is not claimed.

ENG-25 / 14.4: the final SciFact evaluation, paired intervals, saved results and
limitations are complete. The broader issue also asks for a TREC-COVID plan and
review, so the entire issue is not yet complete. No TREC-COVID data/run was started.
