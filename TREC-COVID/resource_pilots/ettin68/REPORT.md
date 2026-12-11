# Ettin-68M five-query resource pilot

Completed 2026-11-26. This is a resource check, not a relevance evaluation. No qrels were read. No full-50 evaluation or Streamlit change was made.

## Decision

The Mac can run this model within the declared per-process limits, but the tested model is too slow for a 1.5-second normal-search target. Keep Ettin-32M as the current app option. A separate full-50 quality experiment is technically feasible if the user wants to investigate the quality/speed tradeoff; this pilot does not establish an accuracy improvement.

The fastest tested 68M setting by median is MPS batch 4: 6.071 s per 100 papers versus 2.893 s for the matched 32M MPS batch 8 run (about 2.10 times as long). Batches 4 and 8 are very close; these ten observations are not enough to claim a reliable small difference between them.

## Method

Same five original queries (1, 12, 25, 38, 50), same BM25 top-100 candidates and cached PostgreSQL-sourced titles/abstracts, 512-token pair limit, float32 SDPA, four Torch CPU threads. Each configuration ran in its own process, serially, with two full warmups and two measured passes over all five queries (10 observations). The unchanged existing resource worker was reused through an additive wrapper; no package upgrades.

Pinned model: `cross-encoder/ettin-reranker-68m-v1`, revision `d166fa88ddde3c42bc3ee92f7df476d941c8204a`, 68,408,321 parameters. Selected 15 files total 277,299,285 bytes; checkpoint LFS hashes and local manifest were verified. Alternative ONNX/OpenVINO exports were not downloaded.

## Results

| Model | Device / batch | Mean s | Median s | Maximum s | Cold ready s | Peak process RSS MiB | Observed MPS driver MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| Ettin-68M | cpu / 1 | 8.851 | 8.751 | 10.181 | 22.93 | 702.6 | 0.0 |
| Ettin-68M | cpu / 4 | 8.659 | 8.577 | 9.741 | 21.80 | 702.7 | 0.0 |
| Ettin-68M | cpu / 8 | 9.469 | 9.392 | 10.625 | 24.96 | 759.3 | 0.0 |
| Ettin-68M | mps / 1 | 6.761 | 6.702 | 7.562 | 20.86 | 503.9 | 1072.6 |
| Ettin-68M | mps / 4 | 6.172 | 6.071 | 6.863 | 19.57 | 487.0 | 1064.6 |
| Ettin-68M | mps / 8 | 6.181 | 6.128 | 7.095 | 19.35 | 488.1 | 1064.6 |
| Ettin-32M | cpu / 4 | 3.277 | 3.187 | 3.933 | 11.32 | 621.0 | 0.0 |
| Ettin-32M | mps / 8 | 2.868 | 2.893 | 3.525 | 11.69 | 600.4 | 1056.6 |

Timing includes tokenization, model compute, host conversion, score validation and sorting 100 pairs. It excludes BM25 retrieval, database fetch, worker IPC, fusion and browser rendering. Cold ready includes imports/model verification, loading and two warmups; it is paid separately from warm per-query timing. At the measured mean, one 50-query 68M scoring pass would require about 5.1 minutes of reranking alone, plus setup and other stages.

RSS and MPS allocations overlap on unified memory and must not be added. MPS counters are observed after forwards/load, not continuous high-water marks. The same 2-GiB RSS and observed-driver guards were maintained; all eight runs completed. These figures cover one isolated worker, not the entire Streamlit app plus all cached engines.

## Consistency and preservation

All 68M CPU/GPU/batch configurations retained the same 100 candidate IDs and returned finite scores. Every top-10 and top-100 order matched CPU batch 1 across all ten observations. Maximum absolute logit difference was 0.0000152587890625. All repeated runs retained their paper order. This checks numerical consistency within 68M, not equality between different models.

Matched 32M controls versus their original pilot: `{"cpu_batch4": {"changed_orders": 0, "maximum_logit_difference": 0.0}, "mps_batch8": {"changed_orders": 0, "maximum_logit_difference": 0.0}}`.

All 357 pre-existing protected file hashes matched except the explicitly allowed `.gitignore` additions. Existing application/engine files, prior measurements and SciFact are unchanged. Both pinned local model manifests verified. The control uses a symlink to the existing 32M model rather than a second copy.

## Limits and next decision

This Mac had other live workloads and substantial existing swap occupancy. System-wide occupied swap changed during both 68M and 32M runs; those counters cannot isolate one model or prove current critical memory pressure. The same-day controls are slower than earlier 32M sessions, so do not present the old 1.6-second result and today's 6.1-second result as a controlled model comparison. Models were measured serially rather than interleaved, so thermal/workload drift is still possible.

Five queries and two repeats provide a practical pilot, not a production latency distribution. At ten samples, nearest-rank p95 equals the maximum; do not imply a precise tail estimate. Relevance quality remains unknown. If approved next, compare 68M standalone and the predeclared 75% 68M / 25% BM25 fusion with the saved 32M options across all 50 queries, including latency. Those 50 queries have already been reused, so results must remain labeled exploratory.
