# AI-judged evaluation on 50 new questions

One frozen run per question compares BM25, BM25 → MiniLM, and BM25 → MiniLM → Haiku. The supplied AI judgments are incomplete and have not been human validated. All 50 questions remain in the primary comparison.

## Primary missing-label bounds

These exact pool-conditional ranges cover every 0/1/2 completion of unknown judgments, including unknowns outside the top10. They are missing-label bounds, **not confidence intervals**, and do not cover AI-label mistakes or documents outside the pool. nDCG uses linear gains, logarithmic discounts, and a recalculated completed-pool ideal ranking; MRR@10 treats grades ≥1 as relevant. Unknown source labels remain null. No corpus-wide recall is claimed.

| Stage | Macro nDCG@10 bounds | Macro MRR@10 bounds | Judged top10 slots | Queries with unknown top10 |
|---|---:|---:|---:|---:|
| bm25 | [0.3637, 0.4577] | [0.7144, 0.7144] | 500/500 | 0 |
| minilm | [0.5381, 0.6975] | [0.8720, 0.8720] | 488/500 | 7 |
| haiku | [0.6304, 0.8232] | [0.9800, 0.9800] | 494/500 | 3 |

The paired differences below share the same hypothetical labels within each query. Bounds are averaged across all50 queries; they are not differences between independently chosen marginal endpoints.

| Later − earlier | Mean nDCG difference bounds | Mean MRR difference bounds | nDCG positive / negative / tie / ambiguous |
|---|---:|---:|---:|
| minilm_minus_bm25 | [0.1587, 0.2631] | [0.1576, 0.1576] | 36 / 9 / 3 / 2 |
| haiku_minus_minilm | [0.0709, 0.1485] | [0.1080, 0.1080] | 35 / 8 / 5 / 2 |
| haiku_minus_bm25 | [0.2653, 0.3701] | [0.2656, 0.2656] | 43 / 4 / 3 / 0 |

Sign counts are descriptive: positive/negative require the entire paired range to lie above/below zero; tie means both endpoints are zero within 1e-12. MRR sign counts and every query's bounds are in comparison.json and per_query_metrics.json.

## Secondary conditional reference

The predetermined 42-question subset has fully judged MiniLM top20 and BM25 top10. Haiku permutes those same20. This subset was frozen before Haiku inference. Scores below use only graded pooled records for IDCG, omit unresolved labels from that reference, and are conditional incomplete-reference scores—not full50 true point scores. Established ir_measures providers and independent arithmetic agree.

| Stage | Judged-reference nDCG@10 | MRR@10 |
|---|---:|---:|
| bm25 | 0.4598 | 0.7196 |
| minilm | 0.6910 | 0.8675 |
| haiku | 0.8143 | 0.9762 |

## Warm uncached core latency

All50 measured requests are included. Haiku primary timing is derived checkpoint-corrected cumulative latency: MiniLM request + Haiku trace − outer generation-wrapper time + summed native-attempt elapsed time. This removes checkpoint instrumentation measured inside the generation wrapper; raw timings and each correction remain saved. These are backend/core measurements, excluding browser rendering, initialization/model load and checkpoint I/O removed by this derivation. Access checks, token counting, retries, validation and fallback remain included.

| Stage/increment | Mean seconds | Median | p95 | Maximum |
|---|---:|---:|---:|---:|
| bm25 | 0.088 | 0.088 | 0.117 | 0.126 |
| minilm | 2.362 | 2.336 | 2.779 | 2.897 |
| haiku | 4.041 | 4.013 | 4.767 | 4.903 |
| minilm_incremental | 2.310 | 2.284 | 2.715 | 2.851 |
| haiku_incremental | 1.679 | 1.623 | 2.105 | 2.324 |

MiniLM increment is its own request minus retrieval/lookup, rather than subtraction of a separately timed BM25 request. Haiku increment is the corrected added stage. p95 uses linear empirical interpolation.

## Generations, retries and cost

All 50 native generation attempts are accounted for, including retries and failures. There were 0 retried queries, 0 full-MiniLM fallbacks, and 0 failed attempts.

Observed usage: 601,987 input and 3,500 output tokens. Verified usage-based cost: **$0.0619487**; reserved amount: $0.275600 against the $0.50 native session cap. Unknown billing flag: **false**. Any unknown-billing attempt remains unknown, not zero. This is an estimate from saved provider usage, not an invoice.

Pricing frozen on 2026-12-01: $0.10/million input tokens and $0.50/million output tokens ([provider pricing](https://platform.claude.com/docs/en/about-claude/pricing)). Local-stage API cost is $0; local hardware/electricity is not monetized.

## Scope and verification

All three stages retain the same100 candidates; Haiku changes only MiniLM's first20 ordering. The evaluator verified the saved request hashes, frozen prompt/model/settings, SHA256(query) opaque-ID mapping, first valid response, at most one corrective retry, exact ranking/fallback, token ledger and reservations. Source judgments, the316 prior protected files, and every full AI-judging artifact were rehashed unchanged. No inference, key access, API calls, browser work or production edits occur in this offline evaluator. A single generative run does not estimate run-to-run model variability.

Artifacts: comparison.json, per_query_metrics.json, per_query_metrics.csv, rankings.tsv, final_verification.json.
