# MiniLM batch sizes8,16 and32

Batch8 was modestly faster in both tests, saving approximately0.1 seconds in the MiniLM stage. Batch32 was slower. All100-paper rankings remained identical for all50 queries. Batch8 produced tiny floating-point score differences; batch32's scores matched exactly. Streamlit still uses16.

## All50-query comparison

| Batch size | Mean | Median | p95 | Peak process RSS | Observed GPU-driver peak |
|---|---:|---:|---:|---:|---:|
| 8 | 2.056 s | 2.053 s | 2.385 s | 415.7 MiB | 1.032 GiB |
| 16 | 2.164 s | 2.177 s | 2.566 s | 435.6 MiB | 1.032 GiB |
| 32 | 3.578 s | 3.504 s | 5.241 s | 416.5 MiB | 1.032 GiB |

These are warm **MiniLM reranking-only** times, not complete BM25/MiniLM/Haiku search times. They include tokenization, padding, inference, CPU score transfer and sorting. Model loading and warm-up are excluded. BM25, PostgreSQL and Haiku were not rerun in this isolated measurement; exact original BM25 candidates and paper text were restored from the saved50-query fixtures. Original retrieval order was reconstructed using `hybrid_rank`, validated as1–100 for each query. Every model initialization verifies pinned model hashes.

Each batch size ran in its own fresh process, sequentially16 →8 →32, with the same shuffled query order and two warm-up queries. This isolates memory allocators, but run order, machine temperature and background activity may affect timing. Batch8 improved mean time by 5.0% in this pass.

## Counterbalanced confirmation

A second, separate test used six fixed queries (1,12,25,38,50,17), each twice, with all six batch-size orders used twice. Each size appeared equally often in first, second and third position. One model stayed loaded; only its batch-size attribute changed. All sizes were warmed before measurement. This phase checks speed, not isolated memory.

| Batch size | Mean over12 requests | Median |
|---|---:|---:|
| 8 | 2.086 s | 2.078 s |
| 16 | 2.175 s | 2.138 s |
| 32 | 2.323 s | 2.307 s |

Batch8 improved mean time by 4.1% here, again about0.1 seconds. Batch32 remained slower, but its3.58-second mean in the sequential full50 run did not repeat at that magnitude: it averaged2.32 seconds in the counterbalanced test. Do not treat the full50 batch32 slowdown as a stable65% penalty. Both measurements support avoiding32 on this workload; neither identifies the exact kernel or hardware cause.

## Scores, rankings and quality

- Batch16 matched every saved reference score and every100-paper order exactly across50 queries.
- Batch8 matched all50 complete rankings, top20 orders, top20 memberships and top10 orders. Maximum score difference versus16 was **0.0000019073486328125**. None of its50 complete score vectors was bit-identical to16, so describing its scores as exactly unchanged would be inaccurate.
- Batch32 matched all50 score vectors and rankings exactly.
- The additional36 counterbalanced requests also preserved every100-paper order; batch8's maximum score difference was again0.0000019073486328125.

Small batch-dependent floating-point differences are consistent with [PyTorch's numerical-accuracy documentation](https://docs.pytorch.org/docs/2.15/notes/numerical_accuracy.html#batched-computations-or-slice-computations), which does not guarantee bit-identical results for mathematically equivalent batched operations. The model weights, float32 precision, device, attention implementation, token limit and paper text were unchanged.

All three MiniLM-only runs had identical supplied-judgment metrics:

| Metric | All three batch sizes |
|---|---:|
| nDCG@10 | 0.7592823006 |
| Recall@100 | 0.1230237258 |
| MRR@10 | 0.8723333333 |

These are **before Haiku**. They are not the full cascade's existing0.8730 nDCG@10 and1.0000 MRR@10.

An additional offline check passed every output through the real Haiku client's request construction, intercepting requests before transport. All50 generation request bodies for each size matched16 byte-for-byte, including prompt, top20 papers, opaque IDs and settings. MiniLM's numeric scores are not sent to Haiku. No keys were read and no API requests were made. Identical inputs do not guarantee identical fresh generative outputs; no new live Haiku quality run was claimed.

## Memory interpretation

Process RSS is the OS lifetime peak, including imports, model loading, warm-up, timing and the separate resource pass. GPU-driver observations were made at query boundaries and, in an untimed additional five-query pass, after model forwards. They are observed allocations, not guaranteed instantaneous peaks.

All three observed GPU-driver peaks were approximately1.03GiB. Driver figures include cached allocator pools and framework allocations, as described by [PyTorch](https://docs.pytorch.org/docs/2.15/generated/torch.mps.driver_allocated_memory.html). RSS and GPU figures overlap on unified memory and must not be added. Batch8's process RSS was about20MiB lower than16 in this test; this is a small difference, not evidence of a substantial total-memory saving. No resource guard was exceeded.

## Decision and preservation

Batch8 is the only promising candidate for a small speed improvement. It does not offer a large full-search speedup, and it does not meet strict bit-for-bit score equality. Keep Streamlit on16 until adopting that measured tradeoff is explicitly requested. All search settings and production files remain unchanged. All 122 protected sources, fixtures, saved rankings and evaluation files passed SHA256 checks. No dependencies were installed, no models downloaded, and API cost was$0.

Evidence: `protocol.json`, `environment.json`, `batch8.json`, `batch16.json`, `batch32.json`, `summary.json`, `comparison_batch*.json`, `counterbalanced_confirmation.json`, `haiku_payload_equivalence.json`, `verification.json` and `protected_before.json`.
