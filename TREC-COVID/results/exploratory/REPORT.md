# Exploratory TREC-COVID experiments

The user authorized exactly three additional configurations, declared in
`../../exploratory_plan.json` before viewing the frozen comparison scores.
These reuse the same 50 evaluation queries and are **exploratory**, not another
independent final test. No original model/result was replaced.

| Model | Stage | nDCG@10 | Recall@100 | MRR@10 | Mean ms |
| --- | --- | ---: | ---: | ---: | ---: |
| bm25 | exploratory | 0.5755 | 0.0937 | 0.7580 | 489.1 |
| baseline | frozen | 0.3992 | 0.0804 | 0.5739 | 66.1 |
| stem_stopwords | exploratory | 0.3772 | 0.0732 | 0.5904 | 42.2 |
| improved | frozen | 0.3117 | 0.0614 | 0.5085 | 65.0 |
| log_only | exploratory | 0.3025 | 0.0563 | 0.5028 | 66.2 |

BM25 is the strongest observed configuration. Its nDCG gain over original TF-IDF
is +0.1763, with unadjusted paired-query interval
[+0.0993, +0.2545].
It has 38 wins, 2 ties and 10 regressions versus
the original. Intervals after trying/selecting alternatives are unadjusted for
multiple comparisons and model selection. An independent dataset or held-out
topic set is needed to confirm a newly selected winner. Shared-paper cluster
uncertainty is not estimable because there is only one connected component.

## What helped and what did not

- **Log TF without stemming** did not beat either original or selected improved
  nDCG. Stemming alone cannot explain the main regression.
- **BM25**, k1=1.5, b=0.75, epsilon=0.25 and the original word tokenizer, achieved
  the strongest aggregate results. It also cost about
  7.4x
  original mean retrieval latency in this run. Its score scale is not cosine or
  probability. Peak worker RSS was 2.51 GiB.
  Tokenization was streamed into the existing library without a duplicate
  corpus-wide token-list allocation; a toy equivalence test confirmed identical
  scores to list input.
- **Removing common word stems while retaining negations** helped compared with
  the selected improved model, but nDCG remained below original TF-IDF. MRR is a
  different objective; inspect all metrics rather than declaring universal wins.
  This is a derived model: keep-feature IDF stays fitted on the corpus, remove
  feature columns from both sides, then renormalize. A fresh-fit fixture verifies
  equivalence. Conversion time reuses the earlier stemmed build and is not an
  end-to-end raw-corpus fitting cost.

## Implementation repair, not another configuration

The first stop-word attempt failed validation because a sparse mask retained
explicit zero entries. No score was reported for that attempt. The correction
eliminates stored zeros before normalization/validation; it does not change the
declared filtering rule. An all-stopword document/query regression test was added.
Original source and failure records are preserved in `failed_attempt_source/`,
`stem_stopwords_failure.json` and the historical `comparison.json`. The completed
three-model aggregate is `comparison_completed.json`; repair provenance is in
`stopword_repair.json`.

All successful runs saved their models, top-100 rankings and 50 per-query metric
rows; every ranking reproduced after reload. No parameter sweeps or per-query
rescues followed. Raw files and original indexes stayed unchanged. All eight
technical/evaluation tests pass. Unjudged top-10 counts, ceiling-aware recall,
per-query deltas and resource summaries are available alongside the rankings.
