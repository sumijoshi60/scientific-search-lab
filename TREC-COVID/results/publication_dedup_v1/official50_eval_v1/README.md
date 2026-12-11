# Official50 evaluation protocol

Run after the100 fresh original/unique searches finish:

```sh
SciFact/.venv/bin/python -B \
  TREC-COVID/results/publication_dedup_v1/official50_eval_v1/evaluate.py \
  --input TREC-COVID/results/publication_dedup_v1/official50_v1/input.json \
  --protected-manifest TREC-COVID/results/publication_dedup_v1/official50_v1/protected_before.json
```

This helper is offline and never starts a search model or accesses credentials.
It requires exactly official query IDs1–50 and their unchanged `text` fields,
both100-ID rankings at BM25/MiniLM/Haiku stages, matching saved result files,
valid timing/cost/retry metadata, and the supplied frozen publication map.

Primary nDCG@10, Recall@100 and MRR@10 use unchanged supplied corpus-ID qrels
through established `ir_measures` providers and independent direct arithmetic.
Grades0/1/2 remain distinct; the two sentinel -1 rows are excluded as before.
Unjudged returned IDs receive zero benchmark credit without a claim of
scientific irrelevance. No publication collapse, alias-label transfer,
max-grade selection, AI relabeling or unknown-completion range changes these
official primary scores. Recall denominators count the supplied positive IDs.

Publication diagnostics separately report verified duplicate slots, conflicting
known alias grades, returned unjudged aliases of officially positive IDs, and
positive original candidate IDs excluded while another alias was retained.
Those are counts and provenance, not replacement relevance judgments or scores.

Both versions are freshly measured under the fixed runner protocol, with
Compare and complete-result cache disabled. Original historical clearer-prompt
scores remain context only. All50 topics have been repeatedly reused, so this
is an exploratory benchmark comparison, not an independent blind final test.

The helper checks protected/frozen file hashes before and after calculation,
retains unknown billing coverage explicitly, computes linear empirical P95,
and writes only `official50_eval_v1/final`. No automatic production promotion.
