# MiniLM score-readback pilot

The deferred-read implementation preserved every score and every100-paper ranking exactly in this five-query pilot, but its speed benefit was negligible. Primary alternating-order means were1.9985s for current code and1.9825s for deferred reads—0.80% faster, approximately16.0ms. Streamlit remains on the current implementation.

## What changed experimentally

Current FP32/batch8 scores100 papers in13 model passes, reading each batch's logits onto the CPU before continuing. The isolated experimental subclass inherits production model construction and repeats exactly the same tokenization,512-token truncation, length sorting, deduplication, per-batch padding, input transfers and13 model calls. It retains the13 small detached output tensors, concatenates them on the GPU and reads all100 scores to CPU once. The unchanged score-to-original-paper mapping and ID tie-break follow. Finite/count validation remains, after the final read; no ranking or validation step was omitted.

Only the explicit score-readback strategy was changed. This is not a change to batch size, model precision or candidate count. Nor does13 →1 explicit score reads mean all synchronization events fell13 →1: input transfers still happen for every batch and model work is unchanged. This pilot did not trace all device synchronization events or prove where remaining wait time occurs.

## Design

Queries1,12,25,38,50, with the frozen original100 BM25 candidates and full supplied titles/abstracts. Pinned MiniLM, float32, MPS, batch8,512-token limit, SDPA, eval/inference mode and existing model initialization are preserved.

Separate fresh workers measured the current and deferred modes on five queries each for memory and a first timing pass. A separate primary timing worker used one unchanged model for both methods, alternated which ran first, and repeated every query twice:10 requests per mode, with each mode first five times and second five times. Model loading and warm-up were excluded. Each method was warmed on two queries before timing. A separate forward-hook pass observed memory without instrumenting the timed passes.

## Speed

| Measurement | Current per-batch reads | One deferred read |
|---|---:|---:|
| Alternating mean,10 requests each | 1.9985 s | 1.9825 s |
| Alternating median | 1.9690 s | 1.9384 s |
| Isolated-process mean,5 queries each | 2.0132 s | 2.0087 s |
| Isolated-process median | 1.9483 s | 2.0228 s |

The isolated mean improved only0.23% (4.6ms); its median became slower. The alternating test showed a small16ms mean saving. These tiny changes are not enough to establish a reliable real-world speed improvement from this pilot. All observations were retained. No full-search latency or Haiku latency was measured.

| Query ID | Alternating current mean | Deferred mean | Time saved |
|---|---:|---:|---:|
| 1 | 1.8266 s | 1.8433 s | -16.8 ms |
| 12 | 1.9247 s | 1.9384 s | -13.7 ms |
| 25 | 2.1690 s | 2.2027 s | -33.7 ms |
| 38 | 2.0362 s | 2.0235 s | +12.6 ms |
| 50 | 2.0362 s | 1.9044 s | +131.7 ms |

## Memory

| Measurement, isolated workers | Current | Deferred |
|---|---:|---:|
| OS process peak RSS | 423.1 MiB | 404.0 MiB |
| Observed MPS tensor allocation peak | 87.0376 MiB | 87.0381 MiB |
| Observed GPU-driver allocation peak | 1.032 GiB | 1.032 GiB |

Process RSS was approximately19.2MiB lower in the deferred worker. This single fresh-process comparison cannot separate startup/allocator variation from an effect of the change. Retained GPU tensors increased observed tensor allocation by only512 bytes; total observed GPU-driver allocation was unchanged. No memory guard was exceeded.

RSS is the OS lifetime high-water mark, including imports, loading, warm-up, inference and the resource pass. GPU figures are observed at query boundaries and after forwards, include allocator/framework caching and are not guaranteed instantaneous peaks. These unified-memory measures overlap and must not be added. The paired worker's memory is not used to compare independent modes.

## Scores, ranks and relevance

Every score matched exactly (maximum absolute difference0). Every full100-paper ranking and top20 order also matched, across the two isolated runs and20 alternating requests. The current control matched saved production batch8 scores and ranks exactly. Model passes stayed13; explicit score reads were13 for the current method and1 for the deferred method.

MiniLM-only five-topic metrics remained identical:

- nDCG@10:0.65798357
- Recall@100:0.07982166
- MRR@10:0.85000000

These are before Haiku and are not the full50 or cascade metrics. Offline capture of actual Haiku request construction confirmed byte-identical generation request hashes on all five queries. No credentials were read or API calls made. The pilot is reassuring about result equivalence for these inputs, not a guarantee for every future input without further checks.

## Conclusion and preservation

The implementation works and preserves the tested results, but removing these explicit score readbacks alone does not yield a meaningful speed gain on this Mac. The13 forward passes and per-batch input transfers remain. We have not measured precisely which of those stages limits throughput, so no specific residual bottleneck is claimed.

Recommendation: keep the existing Streamlit implementation. The observed benefit is too small to justify a live change or an automatic larger evaluation. Production code, all73 protected source/evaluation files, FP32/batch8 settings, existing models and live cache revision remain unchanged. No models or dependencies were downloaded or installed. API cost:$0.

Evidence: `protocol.json`, `per_batch.json`, `deferred.json`, `paired.json`, `paired_per_query.json`, `summary.json`, `verification.json`, `protected_before.json`. Experimental code is `resource_pilots/minilm_score_transfers_v1/pilot.py`, outside live cache-version paths. Its `--summarize` option reads saved measurements without inference.
