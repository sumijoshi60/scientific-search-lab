# Rocchio on original TF-IDF: one exploratory TREC-COVID experiment

## Result

This fixed Rocchio setup did **not** establish a ranking improvement. It slightly
reduced observed nDCG@10, lowered MRR@10, and produced a very small recall increase.
It also roughly doubled same-run mean retrieval latency. Keep the earlier models
and conclusions; no default or saved baseline was replaced.

| Method | nDCG@10 | Recall@100 | MRR@10 |
| --- | ---: | ---: | ---: |
| Original TF-IDF, fresh control | 0.3992 | 0.0804 | 0.5739 |
| Original TF-IDF + Rocchio | 0.3889 | 0.0814 | 0.5131 |
| BM25, unchanged historical reference | 0.5755 | 0.0937 | 0.7580 |

Rocchio nDCG improved on 17 queries, tied on 14 and
regressed on 19. Its first relevant result was at rank 1 for
21 queries versus 23 originally.
It had 10 queries without a listed relevant
top-10 result versus 7 originally.

## Exactly what was implemented

Positive-only Rocchio pseudo-relevance feedback over the unchanged original
full-corpus TF-IDF matrix (171,332 rows, 214,752 columns):

1. Transform the original packaged query text with the saved baseline vectorizer.
2. Retrieve the top 5 positive-cosine papers; tie by original paper-ID string.
3. Average their normalized sparse document vectors using sparse multiplication.
4. Retain all original query features plus the top 20 positive new centroid
   features. New-term ties use the feature string. No extra stopword or term-length
   filter is introduced in this first experiment.
5. Compute q' = 1.0 × q + 0.5 × retained feedback, then L2 normalize.
6. Search the same full matrix again and save up to 100 positive results.

Gamma is zero: there is no negative feedback. Original query terms also receive
their feedback weight, rather than adding only new terms. Blank/unknown queries
return no results; missing feedback or beta=0 falls back to the original vector.
All settings/source hashes were frozen before the run in `protocol.json`.
There was one declared configuration and no parameter sweep or per-query rescue.

Rocchio does not fit a new corpus index. Its separate `model_spec.json` references
the checksum-verified original index and records settings/code hashes; it avoids
making a redundant 380 MiB copy of the same paper matrix. CLI:

```sh
SciFact/.venv/bin/python TREC-COVID/rocchio.py --query "school reopening" --top-k 5
```

The output includes result records, the first-pass feedback IDs and exact added
terms/weights. Streamlit was not changed by this experiment.

## Confidence intervals and interpretation

These are Rocchio-minus-original paired-query 95% percentile intervals:

| Metric | Mean difference | Interval |
| --- | ---: | --- |
| nDCG@10 | -0.0103 | [-0.0344, +0.0124] |
| Recall@100 | +0.0010 | [-0.0033, +0.0055] |
| MRR@10 | -0.0607 | [-0.1136, -0.0194] |

The nDCG/recall intervals include zero, so they do not clearly establish an
improvement or decline. MRR's interval is negative under the query-bootstrap
assumptions. Bootstrap uses 5,000 draws and seed 20261116, matching our earlier
convention. All 50 queries form one connected shared-relevant-paper group, so no
meaningful cluster interval is available. Ordinary query intervals may understate
dependence. This is exploratory reuse of already-inspected queries, not fresh
independent confirmation; intervals are unadjusted for the broader model search.
Uncapped recall and its below-1 ceiling remain unchanged. Unjudged results retain
their positions and get zero credit, without being called truly irrelevant.

## Concrete successes and failures

- **Query 43, violence during the pandemic:** added terms include family, women,
  restrictions and increased. nDCG rises from 0.8502 to 1.0000. This shows how
  feedback can emphasize useful vocabulary when the first results are useful.
  The whole query was reweighted too, so no single added term is proven causal.
- **Query 33, vaccine candidates:** feedback begins with generic "What is
  COVID-19?" records. Added terms include is, role, important, treatments, our and
  pandemic. The first listed relevant result moves from rank 7 to 31, and nDCG
  drops from 0.2727 to 0. This is a concrete query-drift failure.
- **Query 48, school reopening:** added features include moral, distress,
  emotional, facilities and training. Its first listed relevant result drops
  from rank 11 to 36. nDCG is zero both times, so that deterioration would be
  hidden if only the top-10 aggregate were inspected.
- **Query 2, weather:** nDCG rises from 0.6417 to 0.8057, although its feedback
  also adds noisy words. The exact top terms and all result labels are preserved;
  do not assume every added feature is a useful synonym.

These post-hoc illustrations are not a representative causal study. `examples.json`
contains actual query text, all selected expansion weights, feedback titles and
supplied labels (joined only after retrieval), top results and first relevant
positions for original/Rocchio/BM25. `feedback_traces.jsonl` covers every query.

The recurring limitation is the top-result assumption. Unjudged or generic
first-pass titles can supply high-weight features, so Rocchio can reinforce the
wrong topic. This experiment deliberately adds no extra common-word filter;
that is a possible future controlled change, not a fix applied after seeing
these scores. This result does not establish that every Rocchio configuration
fails. It establishes that this declared configuration is not a supported
replacement for our original or strongest observed BM25 method.

## Runtime, checks and preservation

Same-session mean retrieval: original 100.6 ms,
Rocchio 214.3 ms
(2.13×). Mean Rocchio components:
first pass 100.3 ms, feedback/term
construction 1.0 ms, second pass
and assembly 112.9 ms.

Method order alternated by query; both had identical synthetic warmups and shared
the same loaded immutable model. Rocchio timing includes trace bookkeeping.
Loading, writes, metric calculation and reproducibility replay are excluded.
Historical BM25 timing (489.1 ms) is contextual only:
it was not remeasured in this controlled session. Peak process RSS was
932.5 MiB, with no new dense corpus matrix or fitting.

Four targeted tests passed, including the hand-calculated four-paper example,
new-term limits, deterministic ties, empty/unknown queries, beta=0 identity,
input validation and no document-matrix mutation. Both methods saved 5,000 rows.
Fresh baseline IDs/scores and metrics reproduce the historical original run.
Every Rocchio feedback set, added-term list and ranking reproduces after a fresh
model load. Library scores/means match direct arithmetic. Assessment labels were
parsed only after retrieval, trace saving and replay. The two -1 rows remain
unjudged and raw qrels are unchanged. All 189
protected artifact hashes remained unchanged; matrix hashes also verify no
in-memory mutation. SciFact, Country Search, original indexes, earlier reports
and existing apps remain preserved.

## Files and reproduction

- `protocol.json`, `model_spec.json`: fixed settings, source/index checksums.
- `baseline_control/`, `rocchio/`: rankings, per-query metrics, summaries.
- `paired_vs_*.tsv`, `comparison.json`: paired deltas and uncertainty.
- `feedback_traces.jsonl`, `examples.json`: exact feedback/expansion evidence.

From the workspace root:

```sh
cd TREC-COVID
../SciFact/.venv/bin/python -m unittest test_rocchio -v
```

`run_rocchio.py` refuses to overwrite recorded output. A fresh reproduction must
use a separate working copy, preserve the original baseline and reference runs,
then run that entry point once. No automatic tuning, deployment, model selection
from a new held-out set or external messages were performed.
