# MiniLM packed-input staging: five-query pilot

The packed-input experiment preserved every score and every100-paper ranking exactly. Primary alternating-order mean time improved from2.430 to2.309 seconds (4.97%, about120.7ms), but the speed benefit was mixed:6 pairs faster,4 slower, only1.4% median improvement, and no improvement in the second round. Streamlit and its existing cache remain unchanged.

## Experimental change

The current code prepares each batch, copies its three token-input tensors to MPS, scores it and reads its scores onto CPU before the next batch. With100 distinct paper texts and batch8, that gives13 model passes,39 explicit token-input copies and13 explicit score reads.

The experiment tokenizes and pads the same13 batches on CPU first, preserving each batch's own original padded length rather than using a global maximum. It concatenates the39 int64 token tensors into one contiguous CPU buffer, checks every slice against the original CPU tensor, and performs one blocking copy to MPS. Original-shape contiguous GPU views supply the same13 model passes. The small logit outputs are concatenated and read onto CPU once, followed by the existing finite/count checks, mapping and ranking.

Pinned model weights, FP32, MPS, batch8,512-token limit, all100 papers, full supplied text, length sorting, deduplication, seed42, CPU threads, SDPA attention, eval/inference mode and ID tie-breaking remain unchanged. There is no `non_blocking=True` change, omitted readiness requirement or reduced information. Every packed integer slice matched exactly; views retained original shapes, contiguity and dtype.

## Timing design

Queries1,12,25,38,50. Independent fresh workers measured baseline and packed modes for memory and a first timing pass. A separate primary timing worker used one unchanged model, alternating which method ran first for each query, with two repetitions per topic (10 timed searches per method). Each method was first five times and second five times. Both were warmed before timing. Memory hooks ran in an additional untimed pass. The baseline control reproduced the saved current batch8 scores and all ranks exactly.

Times include tokenization, packing/validation where applicable, copies, model passes, score collection and sorting. Initial loading, warm-up, memory-hook passes, BM25, PostgreSQL, Haiku, caching and browser rendering are excluded. These are MiniLM-only times, not complete-search latency.

## Speed

| Measurement | Current | Packed inputs + one score read |
|---|---:|---:|
| Alternating mean | 2.4299 s | 2.3092 s |
| Alternating median | 2.2962 s | 2.2640 s |
| Separate-worker mean | 3.9156 s | 2.3036 s |
| Separate-worker median | 4.2605 s | 2.4134 s |

The separate baseline run was unusually slow relative to our earlier measurements and the subsequent alternating run. Therefore the apparent41% isolated-run improvement should not be presented as a dependable speedup. The primary comparison is the alternating test, which still has substantial variation:

| Round | Current mean | Packed mean |
|---|---:|---:|
| 1 | 2.8081 s | 2.5346 s |
| 2 | 2.0518 s | 2.0838 s |

The first round improved, while the second became slightly slower. The mRNA-vaccine query50 was slower with packing in both rounds. The overall mean gain is a possible small benefit, not an established universal improvement. All results are retained; none was dropped or substituted.

| Query | Repeat | Current | Packed | Time saved |
|---|---:|---:|---:|---:|
| 1 | 1 | 2.6820 s | 2.7631 s | -81.2 ms |
| 12 | 1 | 2.4660 s | 2.0077 s | +458.3 ms |
| 25 | 1 | 3.3198 s | 2.3723 s | +947.6 ms |
| 38 | 1 | 3.0153 s | 2.5877 s | +427.6 ms |
| 50 | 1 | 2.5573 s | 2.9424 s | -385.1 ms |
| 1 | 2 | 2.0512 s | 1.8224 s | +228.8 ms |
| 12 | 2 | 2.0706 s | 1.8653 s | +205.3 ms |
| 25 | 2 | 2.1263 s | 2.0787 s | +47.7 ms |
| 38 | 2 | 1.9970 s | 2.1557 s | -158.7 ms |
| 50 | 2 | 2.0138 s | 2.4971 s | -483.2 ms |

## Packed-path timing breakdown

Mean times within the10 paired packed calls:

| Block | Mean |
|---|---:|
| CPU tokenization, per-batch padding, packing and exact-input checks | 0.1161 s |
| One blocking input transfer | 0.0009 s |
| Original-shape GPU view setup | 0.0001 s |
| The13 model-forward calls | 2.1574 s |
| Final score collection | 0.0298 s |

Model-call time includes any waiting/synchronization inside those calls; it is neither pure CPU submission time nor independently measured GPU kernel time. Likewise score collection includes waiting for results as well as the copy. The small measured input-copy block does not prove transfer-related waits disappeared. We did not trace every internal synchronization event, and no specific remaining operator bottleneck is claimed.

## Memory

| Isolated-worker observation | Current | Packed |
|---|---:|---:|
| Process peak RSS | 430.1 MiB | 404.0 MiB |
| Observed MPS tensor allocation peak | 87.038 MiB | 87.834 MiB |
| Observed GPU-driver allocation peak | 1.032 GiB | 1.032 GiB |

Packed inputs increase observed live GPU tensor storage by approximately0.796MiB, while driver allocation stays the same. The lower process RSS in one separate worker is not proof that staging reduces overall RAM; startup/allocator variation can affect this comparison. The packed token buffer was less than1MiB for each tested query. Both resource guards passed.

RSS is the OS lifetime peak including loading, warm-up and checks. GPU readings are observed at query boundaries and after model forwards and include framework/allocator caching; they are not guaranteed instantaneous peaks. Unified-memory numbers overlap and must not be added. The paired worker's shared allocator memory is excluded from the independent-mode comparison.

## Scores and rankings

Across all30 recorded method/query executions, every score and every100-paper order matched the control exactly. Maximum score difference was0. All top20 IDs and positions stayed identical. Model-pass count remained13, explicit input copies were39 →1 and explicit score reads13 →1. These counts refer to this code's tensor transfers, not every transfer or synchronization inside PyTorch.

The five-query MiniLM-only metrics stayed unchanged: nDCG@10=0.65798357, Recall@100=0.07982166, MRR@10=0.85000000. These are not the full50 or Haiku-cascade metrics.

Offline capture of the real Haiku request builder confirmed byte-identical inputs for all five topics. No API calls or credential reads were made. This demonstrates exact equivalence for the tested inputs, not a guarantee for all future inputs without wider verification.

## Decision and preservation

The approach is promising for preserving results and possibly saving a small amount of time, but this pilot does not establish a consistent speed advantage. Keep the current live implementation. A broader paired comparison would be needed before adopting it; no50-query run or deployment was performed automatically.

Streamlit source, FP32/batch8 settings, existing models/evaluations, all73 protected files and the current persistent-cache revision were verified unchanged. The experiment lives under `resource_pilots/minilm_packed_inputs_v1/`, outside live cache-version paths. No dependencies or models were installed/downloaded. API cost:$0.

Evidence: `protocol.json`, `per_batch.json`, `packed.json`, `paired.json`, `summary.json`, `observations.json`, `round_comparison.json`, `verification.json`, `protected_before.json`. Experimental implementation: `packed_model.py`; runner: `pilot.py`. `--summarize` reads saved results without inference.
