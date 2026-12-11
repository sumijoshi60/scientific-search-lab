# Complete batch8 BM25 → MiniLM → Haiku search

Five live searches completed using the current Streamlit engine, batch8, Compare disabled and unchanged search settings. Same query IDs and order as before:1,12,25,38,50. This compares a new batch8 run with the previous optimized-transport batch16 run in `../haiku_connection_reuse_v1/` (its `after` records), rather than with the older client that repeated access checks.

## Complete-search speed

| Measurement | Before: batch16 | New: batch8 |
|---|---:|---:|
| Mean complete request | 4.756 s | 4.375 s |
| Median complete request | 5.009 s | 4.263 s |
| Slowest of five | 5.259 s | 4.844 s |
| Fastest of five | 3.993 s | 4.047 s |
| Mean local BM25/PostgreSQL/MiniLM stage | 2.277 s | 2.129 s |
| Mean cached access check | 0.0007 s | 0.0005 s |
| Mean token counter | 0.332 s | 0.376 s |
| Mean Haiku generation request | 2.144 s | 1.869 s |

The observed mean saving is 0.380 seconds (8.0%). The local stage improved by 0.148 seconds. Haiku also happened to respond faster, while token counting was slower. Therefore the complete8% improvement cannot all be credited to batch8. This is a historical five-query comparison, not a new interleaved batch16/batch8 causal experiment. The earlier local counterbalanced experiment remains the better evidence for the approximately0.1-second batching benefit.

| Query ID | Before | New | Seconds saved |
|---|---:|---:|---:|
| 1 | 4.503 s | 4.118 s | +0.384 s |
| 12 | 3.993 s | 4.047 s | -0.054 s |
| 25 | 5.015 s | 4.844 s | +0.171 s |
| 38 | 5.009 s | 4.263 s | +0.746 s |
| 50 | 5.259 s | 4.605 s | +0.654 s |

Times are engine request latency after preparation, including actual PostgreSQL retrieval, MiniLM, counter, remote Haiku generation, validation and assembly. Initial loading/warm-up and browser rendering are excluded. Preparation did not make paid calls. No extra paid practice search was used. All five new searches remain above1.5 seconds.

## Reliability, settings and cost

Five paid calls; zero retries, zero invalid outputs and zero fallbacks. Each query succeeded on its first attempt. All model-access checks during these searches were cache hits. Estimated usage cost was **$0.0058127** (approximately0.58 US cents); provider billing is authoritative. No usage costs were unknown. The existing caps, token counting, one-corrective-retry policy and full MiniLM fallback remained enabled.

The actual loaded worker confirmed batch8 on MPS. No production settings or files were edited for this benchmark. Query and paper text, pinned models, float32,100 candidates,512 MiniLM tokens, Haiku clearer prompt, top20,1024 output-token cap, opaque-ID policy, connection reuse and access cache remained unchanged. Every local100-paper ranking matched the saved reference. Score differences were within the previously measured0.000002 bound. Each initial generation request hash matched the offline-verified batch16 request exactly.

## Fresh-output quality caveat

| Metric on these five topics only | Previous batch16 live run | New batch8 live run |
|---|---:|---:|
| nDCG@10 | 0.738725 | 0.721905 |
| Recall@100 | 0.079822 | 0.079822 |
| MRR@10 | 1.000000 | 1.000000 |

All five fresh final rankings differed from the earlier live outputs despite identical request bodies. The small nDCG decrease is consistent with the Haiku variability already observed between identical requests; it cannot be attributed to a changed MiniLM order or changed prompt, since neither changed. This sample is not proof that batch8 changes relevance, nor a claim that live Haiku outputs stay identical. These five-query values are not the full50 evaluation scores. Existing50-query evaluations remain saved and were not overwritten.

Evidence: `summary.json`, `queries.json`, `attempts.json`, `preparation.json`, `verification.json`, `protected_before.json`. Started paid runs cannot be repeated accidentally; `benchmark_batch8_live.py --summarize` only reads existing results.
