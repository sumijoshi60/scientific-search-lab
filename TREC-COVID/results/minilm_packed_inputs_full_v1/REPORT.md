# Packed-input MiniLM versus current code: all50 TREC-COVID queries

Packed inputs preserved every score and every100-paper ranking exactly on all50 queries. The primary alternating-order mean improved by1.58%: 2.1361 → 2.1024 seconds, a saving of33.7ms in MiniLM alone. Median and p95 also improved slightly. Process peak RAM was approximately16MiB higher, and observed GPU-driver allocation was unchanged. Streamlit and its existing result cache remain unchanged.

## Fixed experiment

All50 topics;100 original BM25 candidates for each; pinned MiniLM-L6-v2; FP32; MPS; batch8;512-token query/paper limit; identical text, truncation, length sorting, deduplication, per-batch padding, model initialization, inference/eval mode, attention implementation and ID tie-break. The current method reads inputs/scores per batch. The experimental method is the exact same `PackedInputMiniLM` implementation from the five-query pilot; its source hash is protected.

Packed inputs are39 original int64 tensors (three inputs per batch,13 batches), concatenated into one CPU buffer, checked slice-by-slice, copied once to MPS with a blocking transfer and viewed with each original batch shape. The same13 model passes run, followed by one score read instead of13. No asynchronous-copy flag, precision, candidate-depth or token-limit change was made. No relevance judgments or saved rankings were used to generate predictions; they were used afterward for comparison and evaluation.

The FP32 control reproduced every saved current batch8 score and ranking exactly for all50 queries. Every packed integer slice was also checked for exact equality, with GPU views preserving original dtype and contiguous shape.

## Measurement design

Three sequential fresh workers: current alone, packed alone, then the paired comparison. Each isolated worker ran all50 queries normally once; memory was observed at query boundaries and in a separate untimed forward-hook pass on five fixed queries. OS process peak RSS covers the entire worker lifetime.

The main timing comparison used one unchanged model and the same seeded shuffled50-query order, running both methods for each query. The first method alternated: current first25 times, packed first25 times. Every topic therefore has one timed result per method in the paired pass. Warm-up was excluded. These50 observations per method do not establish a long-run latency distribution or universal hardware-independent speedup.

Timings include tokenization, packing/checks for the packed method, device transfers,13 model passes, score collection, validation, mapping and sorting. They exclude loading, warm-up, memory hooks, database/BM25 retrieval, Haiku, the complete-result cache and browser rendering. **These are MiniLM-only times, not complete-search latency.** All timings were retained without removing slow cases.

## Speed

| Primary alternating comparison | Current | Packed |
|---|---:|---:|
| Mean | 2.1361 s | 2.1024 s |
| Median | 2.1122 s | 2.0906 s |
| p95 | 2.5268 s | 2.4537 s |

Packed was faster in39 topic pairs and slower in11. Mean saving was33.7ms; median per-topic saving was24.2ms. The ratio of medians improved1.02% and observed p95 improved2.89%.

The separate isolated timing means were2.1690s current and2.0702s packed, a4.55% gain. The alternating result is the primary comparison because it better balances changing load and temperature. The earlier five-query5% mean gain was not reproduced at that magnitude across the full paired run.

Packed-path stage means during the paired pass were:

| Packed block | Mean |
|---|---:|
| CPU preparation, padding, packing and exact-input checks | 0.11633 s |
| Blocking packed-input transfer | 0.00080 s |
| Original-shape GPU views | 0.00013 s |
| The13 model-forward calls | 1.95304 s |
| Final score collection | 0.02768 s |

Model-call time includes any synchronization/waiting inside those calls; it is not independently measured GPU kernel time. Score collection also includes waiting for completion. The experiment reduces explicit tensor-transfer calls, not necessarily every hidden device synchronization. No specific remaining internal operator bottleneck was identified.

## Memory

| Independent worker | Current | Packed |
|---|---:|---:|
| Peak process RSS | 400.3 MiB | 416.4 MiB |
| Observed MPS tensor allocation peak | 87.038 MiB | 87.834 MiB |
| Observed GPU-driver allocation peak | 1.032 GiB | 1.032 GiB |

Process peak RAM was16.1MiB higher and observed live MPS tensor allocation approximately0.796MiB higher in the packed worker. Driver allocation stayed the same. This is not a memory-saving result. A single pair of process RSS high-water marks also includes startup and allocator variation, so the entire RSS difference cannot be assigned confidently to staging alone.

GPU observations occur at query boundaries and after forwards in a five-query resource pass. They include allocator/framework caching and are not guaranteed instantaneous maxima across all operations. CPU/GPU figures overlap on unified memory and must not be added. Neither worker exceeded the2GiB RSS /3GiB driver guard. Shared paired-worker allocator memory is not used to compare the modes.

## Scores, rankings and evaluation

All200 recorded query/method executions (50 current isolated,50 packed isolated,100 paired) matched the verified control scores and all100 paper ranks exactly. Maximum score difference was0. This includes identical top20 and top10 paper identities and order for all50 topics. The exported `per_batch_rankings.tsv` and `packed_rankings.tsv` are byte-identical.

The same supplied judgments and established library/direct-arithmetic verification were used:

| MiniLM-only metric on all50 topics | Current | Packed |
|---|---:|---:|
| nDCG@10 | 0.75928230 | 0.75928230 |
| Recall@100 | 0.12302373 | 0.12302373 |
| MRR@10 | 0.87233333 | 0.87233333 |

Offline capture of the real Haiku request builder confirmed byte-identical generation request hashes for all50 topics. No credentials were read and no API requests sent. Fresh Haiku outputs and full-cascade latency were not evaluated; its existing generative variability remains. These are the existing reused exploratory topics, not new held-out validation, and exact equality on them is not a universal guarantee for every future input or device.

## Practical conclusion

The larger comparison supports a small measured execution improvement with exact score/ranking equivalence on this benchmark. It does not support a large reduction in uncached-search latency: only about34ms is saved in MiniLM on average, with slightly higher observed process RAM. I would keep the current live implementation rather than treat this as a substantial speed improvement. No deployment was performed.

All74 protected source/evaluation files, the original packed-model implementation, existing models and the live result-cache revision were verified unchanged. Experimental code lives under `resource_pilots/minilm_packed_inputs_full_v1/`, outside the live cache's tracked runtime/model paths. No installation or model download was required. API cost:$0.

## Per-query paired timings

| Query ID | Current | Packed | Time saved |
|---|---:|---:|---:|
| 1 | 1.9746 s | 1.9797 s | -5.1 ms |
| 2 | 1.8801 s | 1.8951 s | -15.1 ms |
| 3 | 2.0641 s | 2.0491 s | +15.0 ms |
| 4 | 2.2891 s | 2.3152 s | -26.1 ms |
| 5 | 2.5694 s | 2.0977 s | +471.6 ms |
| 6 | 2.1398 s | 2.1299 s | +9.9 ms |
| 7 | 2.1929 s | 2.1178 s | +75.0 ms |
| 8 | 2.1054 s | 2.0834 s | +22.0 ms |
| 9 | 1.7993 s | 1.7890 s | +10.2 ms |
| 10 | 2.0335 s | 2.0090 s | +24.6 ms |
| 11 | 2.2123 s | 2.2489 s | -36.6 ms |
| 12 | 1.9602 s | 1.9429 s | +17.4 ms |
| 13 | 1.9281 s | 1.9198 s | +8.3 ms |
| 14 | 1.9753 s | 1.9273 s | +48.0 ms |
| 15 | 2.1141 s | 2.0774 s | +36.7 ms |
| 16 | 2.2587 s | 2.2314 s | +27.3 ms |
| 17 | 2.2213 s | 2.1372 s | +84.1 ms |
| 18 | 2.0864 s | 1.9277 s | +158.7 ms |
| 19 | 1.8195 s | 1.7811 s | +38.4 ms |
| 20 | 2.4429 s | 2.3863 s | +56.6 ms |
| 21 | 2.2497 s | 2.2150 s | +34.7 ms |
| 22 | 2.0358 s | 2.0183 s | +17.4 ms |
| 23 | 2.3951 s | 2.3940 s | +1.1 ms |
| 24 | 2.2387 s | 2.2026 s | +36.1 ms |
| 25 | 2.4747 s | 2.5169 s | -42.2 ms |
| 26 | 2.2125 s | 2.0524 s | +160.1 ms |
| 27 | 2.0339 s | 1.9926 s | +41.3 ms |
| 28 | 2.4249 s | 2.3436 s | +81.3 ms |
| 29 | 2.2141 s | 2.1987 s | +15.3 ms |
| 30 | 2.2183 s | 2.2959 s | -77.6 ms |
| 31 | 1.9649 s | 1.9455 s | +19.4 ms |
| 32 | 2.1799 s | 2.5026 s | -322.7 ms |
| 33 | 1.9843 s | 1.9578 s | +26.4 ms |
| 34 | 2.2060 s | 2.0377 s | +168.2 ms |
| 35 | 2.0046 s | 1.9333 s | +71.3 ms |
| 36 | 2.0849 s | 2.1502 s | -65.3 ms |
| 37 | 2.1536 s | 2.1390 s | +14.6 ms |
| 38 | 2.0672 s | 2.1150 s | -47.9 ms |
| 39 | 1.8097 s | 1.7859 s | +23.8 ms |
| 40 | 2.1553 s | 2.1290 s | +26.2 ms |
| 41 | 2.2598 s | 2.2151 s | +44.6 ms |
| 42 | 2.0684 s | 1.9841 s | +84.3 ms |
| 43 | 1.7225 s | 1.6950 s | +27.6 ms |
| 44 | 2.5883 s | 2.1048 s | +483.4 ms |
| 45 | 1.8843 s | 1.8574 s | +26.9 ms |
| 46 | 2.6629 s | 2.6812 s | -18.3 ms |
| 47 | 2.0386 s | 2.0156 s | +23.0 ms |
| 48 | 2.1103 s | 2.3441 s | -233.8 ms |
| 49 | 2.3314 s | 2.3161 s | +15.3 ms |
| 50 | 1.9632 s | 1.9327 s | +30.4 ms |

Evidence: `protocol.json`, `per_batch.json`, `packed.json`, `paired.json`, `paired_queries.json`, `summary.json`, `observations.json`, `verification.json`, `per_batch_rankings.tsv`, `packed_rankings.tsv`, `protected_before.json`. Runner: `resource_pilots/minilm_packed_inputs_full_v1/pilot.py`; its `--summarize` option reads saved results without inference.
