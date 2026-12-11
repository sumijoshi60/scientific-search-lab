# MiniLM and Haiku stage profile

The two main delays are MiniLM scoring locally and the Haiku request. Search settings and production sources were not changed. This diagnostic made no paid API calls.

## New local measurement: all50 TREC-COVID queries

Two preparation queries loaded/warmed the existing engine; preparation is excluded. Each measured query used the same multifield BM25 index, PostgreSQL records, pinned MiniLM, MPS device, float32 precision, 512-token limit and batch size16. Compare was unused.

| Local operation | Mean |
|---|---:|
| BM25 retrieval | 0.0646 s |
| PostgreSQL fetch of100 papers | 0.0143 s |
| PostgreSQL begin + finish | 0.0018 s |
| MiniLM scoring, including tokenization/batching/sorting | 2.1270 s |
| MiniLM process communication overhead | 0.0095 s |
| Complete local stage | 2.2173 s |

MiniLM scoring accounts for 95.9% of the local-stage mean. Complete local p95 was 2.543 seconds; MiniLM scoring p95 was 2.458 seconds. Every query had100 distinct paper texts, so current deduplication does not reduce work on these topics. Current size16 requires seven model batches for100 texts.

All50 MiniLM document orders matched the saved clearer-prompt fixtures exactly. Maximum score difference was zero. This confirms the local diagnostic did not change retrieval or scoring. No new Haiku outputs or full-cascade quality evaluation were generated.

## Existing paid-call evidence: five optimized-client queries

Reused `../haiku_connection_reuse_v1/live_records.json` and `live_attempts.json`; no calls were repeated.

| Remote operation | Mean |
|---|---:|
| Cached model-access check | 0.0007 s |
| Token counter | 0.332 s |
| Haiku generation HTTP request | 2.142 s |

The last timer includes sending the body, waiting for the provider (queue and computation), receiving the response and decoding JSON. The non-streaming client does not expose separate upload, provider compute and download timings. Calling all of it pure model inference would be inaccurate.

Mean billed input was 11275.4 tokens and output was 70 tokens. The model already returns a compact ranking. These five remote queries and the50 local queries are different measurement sets: adding their means would not be a newly measured complete-search average. The previous five-query complete-search mean remains4.756 seconds.

## Proposed next experiment, not implemented

Compare MiniLM batch sizes8 and32 with the current16 in a separate local pilot. This changes how many of a single query's papers are processed together; it does not wait to combine different users' queries. Keep model weights, float32, all100 candidates, text and token limits unchanged. Measure latency and memory, and compare scores and rankings before adopting any setting. Changing batch shapes can affect numerical results, so equal quality must be verified. Expand to all50 if a pilot is promising.

Larger batches are not guaranteed faster and can consume more memory; the [official Transformers batching documentation](https://huggingface.co/docs/transformers/en/main_classes/pipelines#pipeline-batching) emphasizes measuring on the actual hardware and workload. This is a test proposal, not a predicted speedup.

BM25/PostgreSQL are already a small part of the delay. Even removing their entire measured time would save only about0.08 seconds. Reducing MiniLM candidate count or shortening the Haiku papers could affect relevance, so neither was done. The observed Haiku round trip alone exceeds1.5 seconds in the five-query sample; a MiniLM-only optimization cannot establish a1.5-second full-pipeline target.

Evidence: `summary.json`, `local_queries.json`, `preparation.json`, `protected_before.json`. Source hashes were checked unchanged after profiling.
