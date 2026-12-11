# Haiku connection reuse and model-access cache

Implemented for TREC-COVID's BM25 → MiniLM → Haiku top20 route. This is a transport change; models, prompt, candidate depths and ranking policy are unchanged.

## Measured speed

Five paired live normal searches, query IDs 1, 12, 25, 38 and 50; Compare unused. The order alternated before/after and after/before. Both clients used the same warmed local engine and initial generation request bodies. Initial loading and preparation are excluded, as in the previous warm-search measurements. This is engine request latency, not browser rendering time.

| Measurement | Previous client | Updated client |
|---|---:|---:|
| Complete search, mean | 5.125 s | 4.756 s |
| Complete search, median | 5.046 s | 5.009 s |
| Local retrieval + MiniLM, mean | 2.300 s | 2.277 s |
| Model-access check, mean | 0.467 s | 0.0007 s |
| Token counter, mean | 0.415 s | 0.332 s |
| Haiku generation, mean | 1.938 s | 2.142 s |
| Access check + counter, 10 separate free pairs | 0.889 s | 0.355 s |

Complete-search mean improved by 0.370 seconds (7.2%). Free network-only checks improved by 60.1%. Haiku generation was slower in the updated sample, so the complete-search gain is smaller than the isolated network saving. A five-query sample cannot establish a precise long-run speedup or tail latency. Normal search is still above 1.5 seconds.

| Query ID | Before | After | Time saved |
|---|---:|---:|---:|
| 1 | 5.046 s | 4.503 s | +0.544 s |
| 12 | 4.475 s | 3.993 s | +0.482 s |
| 25 | 5.217 s | 5.015 s | +0.202 s |
| 38 | 4.617 s | 5.009 s | -0.393 s |
| 50 | 6.273 s | 5.259 s | +1.014 s |

## Quality checks

All 50 recorded clearer-prompt responses were replayed through both clients. Token-count and generation request bodies were byte-identical. All 100 document IDs and their order, per-query metrics and aggregate metrics were identical:

- nDCG@10: 0.873032222143791
- Recall@100: 0.12302372576460044
- MRR@10: 1.0

This is a controlled replay of existing responses, not 50 fresh paid generations.

The five paired fresh searches also verified identical local MiniLM candidates and scores, identical initial paid request bodies, and unchanged ranks 21–100. Their metrics were:

| Five-query live sample | Before | After |
|---|---:|---:|
| nDCG@10 | 0.726001 | 0.738725 |
| Recall@100 | 0.079822 | 0.079822 |
| MRR@10 | 1.000000 | 1.000000 |

Haiku returned different top20 orders in all five pairs despite identical inputs. The small nDCG difference reflects generative variation; it is not evidence that connection reuse improves relevance. There was no observed quality reduction in this sample, but live rankings are not guaranteed identical. These five topics are a different averaging set from the full50, so their metric values should not be compared directly with the full50 aggregate. All TREC-COVID topics remain reused exploratory queries.

Ten paid calls completed, zero retries, zero fallbacks. Total estimated usage cost: $0.0116254; provider billing is authoritative. Preparation made no paid calls. Twenty additional token-counter calls were free. No completed evaluation was overwritten.

## Implementation and safeguards

- One Requests Session per live client/engine, using connection pooling and verified TLS. Fully consumed responses return connections to the pool. No implicit proxy/netrc settings, automatic HTTP redirects or automatic transport retries.
- Successful model-access metadata cached for 300 seconds using a monotonic clock. Key/model/API-version changes rebuild the pool and invalidate access. HTTP401/403 invalidate access; failed checks are never cached.
- Preparation performs one metadata GET, with no paid warm-up. Closing the engine releases pooled connections without clearing its spending reservation.
- Every paid attempt still has token counting, the same input limits, output1024 limit, schema/ID validation, one corrective retry and full MiniLM fallback. No search-result cache or shorter paper text was introduced.
- The previous client, engine and README are in `previous/`. Existing rankings and evaluations are protected by `protected_before.json`.

Nineteen offline tests passed. SHA256 checks confirmed all97 protected source, ranking and evaluation files stayed unchanged. No credentials were found in generated artifacts.

Evidence: `replay_verification.json`, `live_comparison.json`, `live_records.json`, `free_network_records.json` and `live_attempts.json`. The benchmark refuses to repeat a started paid run; `benchmark_haiku_connections.py --summarize` reads saved results without API calls.

Requests documents Session connection pooling and keep-alive in its [official documentation](https://requests.readthedocs.io/en/latest/user/advanced/).
