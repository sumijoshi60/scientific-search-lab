# Ettin-32M: five-query resource pilot

**The Mac can run this model in a controlled separate worker.** The fastest tested setup was Apple MPS, batch 8: **1.616 s median to rerank 100 papers**. The matched current MiniLM control was **1.397 s median** on MPS, batch 16. Quality has not been evaluated. The full 50-query evaluation was not run.

## Fixed scope

Used only query IDs 1, 12, 25, 38 and 50, with the same fixed new BM25 top-100 candidates and cached PostgreSQL-sourced titles/abstracts. Two complete synthetic-query warmups preceded two timed passes over the five actual queries per configuration. All inference was fresh, with no query-answer cache. No relevance judgments were read and no nDCG/Recall/MRR metrics were calculated.

Pinned model: cross-encoder/ettin-reranker-32m-v1 at revision b33e5ceb5110773ea9cf5e00c9bedc83a8c2afdd. All 15 downloaded files are hashed in model_manifest.json. The model has 32,031,745 parameters as loaded, including the modular classifier head. Inputs were capped at 512 combined tokens, float32, SDPA attention, four CPU threads. No CUDA FlashAttention or torch.compile was requested.

## Speed

All numbers below are **reranking-only**: tokenization, inference, host conversion, validation and ranking of the 100 cached papers. They exclude candidate retrieval, PostgreSQL lookup, model IPC, fusion and browser rendering. Ten calls across five unique queries are a small descriptive resource pilot; these p95 values are not service guarantees.

| Model/configuration | Median s | Mean s | p95 s | Maximum s | Calls over 1.5 s |
|---|---:|---:|---:|---:|---:|
| Ettin cpu_batch1 | 2.300 | 2.373 | 2.705 | 2.785 | 10/10 |
| Ettin cpu_batch4 | 2.005 | 2.022 | 2.293 | 2.360 | 10/10 |
| Ettin cpu_batch8 | 2.072 | 2.096 | 2.323 | 2.323 | 10/10 |
| Ettin mps_batch1 | 2.192 | 2.210 | 2.406 | 2.424 | 10/10 |
| Ettin mps_batch4 | 1.700 | 1.704 | 1.927 | 1.949 | 10/10 |
| Ettin mps_batch8 | 1.616 | 1.598 | 1.722 | 1.722 | 9/10 |
| Existing MiniLM cpu, batch16 | 1.889 | 1.890 | 2.062 | 2.094 | 10/10 |
| Existing MiniLM mps, batch16 | 1.397 | 1.412 | 1.503 | 1.529 | 1/10 |

MPS batch 8 was fastest among the declared Ettin configurations. Its median was approximately 0.219 s (16%) slower than the matched MiniLM MPS control. These are separate serial runs, so temperature and background load can contribute. The current MiniLM route retains its existing length batching and exact-text deduplication; Ettin uses the supported Sentence Transformers predictor. This compares the actual pilot implementations, not architecture speed in isolation.

Ettin already exceeds the 1.5-second target at the reranking stage on the median query in this sample. Full search adds work. It should be treated as a potential quality option, not an established speed improvement. All five topics need a broader end-to-end benchmark before any latency claim beyond this pilot.

## Loading and warm-up

| Ettin configuration | Import + asset verification s | Model construction/device transfer s | Two warmup passes s | Ready after s |
|---|---:|---:|---:|---:|
| cpu_batch1 | 4.084 | 0.234 | 4.452 | 8.770 |
| cpu_batch4 | 3.493 | 0.211 | 3.810 | 7.514 |
| cpu_batch8 | 3.401 | 0.203 | 3.868 | 7.472 |
| mps_batch1 | 3.515 | 0.477 | 5.411 | 9.403 |
| mps_batch4 | 3.520 | 0.353 | 3.812 | 7.684 |
| mps_batch8 | 3.582 | 0.368 | 3.721 | 7.672 |

The recommended configuration took about **7.67 seconds** for worker imports/verification, model loading and two warmups, measured inside the worker. Python process launch and file-read overhead outside those fields are separate in run_status.json. Loading is paid once per worker; warmed request times exclude it. A later app integration should retain this preparation distinction.

## Memory and storage

| Configuration | OS peak process RSS MiB | Observed MPS tensor allocation peak MiB | Observed MPS driver allocation peak MiB |
|---|---:|---:|---:|
| Ettin cpu_batch1 | 527.2 | 0.0 | 0.0 |
| Ettin cpu_batch4 | 543.5 | 0.0 | 0.0 |
| Ettin cpu_batch8 | 622.0 | 0.0 | 0.0 |
| Ettin mps_batch1 | 486.7 | 123.9 | 1056.6 |
| Ettin mps_batch4 | 488.0 | 128.5 | 1064.6 |
| Ettin mps_batch8 | 600.7 | 134.6 | 1064.6 |
| MiniLM cpu, batch16 | 799.4 | 0.0 | 0.0 |
| MiniLM mps, batch16 | 402.4 | 87.1 | 1056.6 |

For Ettin MPS batch 8, process RSS peaked around **601 MiB** and the observed MPS driver allocation reached about **1065 MiB (1.04 GiB)**. These overlap within unified memory and **must not be added** as a total. RSS is the OS process high-water mark; MPS counters were sampled after model load/forward passes, so they are observed peaks rather than continuous device high-water marks. Driver allocation includes allocator/workspace caches. These figures do not include every existing app or other search worker.

No measured configuration hit the 2-GiB per-process RSS or observed MPS-driver limits. All ran in fresh processes and exited normally. However, during the first MPS trial, system-wide occupied swap increased from 4678.88 to 5408.50 MiB (about 730 MiB). It was roughly stable across the following Ettin GPU configurations. This machine already had substantial swap use. These shared counters also include other apps, so the increase cannot be assigned entirely to Ettin, and stable occupied swap is not proof of zero paging. Keep the resource conclusion cautious: one controlled worker fits; simultaneous large-model loading has not been tested.

The pinned payload totals **131,782,143 bytes (125.7 MiB)**. The downloaded model folder occupied approximately 138 MiB of filesystem blocks including metadata, and the separate dependency overlay about 151 MiB. Roughly 11 GiB of disk remained free after setup. Existing Torch was reused, avoiding a duplicate large Torch installation.

## Compatibility and numerical checks

The existing working environment uses Transformers 4.57.6 and Hub 0.36.2. Created a separate .venv-ettin32 overlay with Transformers 5.7.0 and Hub 1.5.0, matching the model configuration generation. It imports existing PyTorch 2.15.0 and Sentence Transformers 5.7.0 read-only from .venv-semantic. The current environment was not upgraded. Exact added package versions are in requirements-overlay.txt and the import-path arrangement is in environment.json.

Ettin is a modular ModernBERT model with CLS pooling and its released Dense/LayerNorm/Dense head. Loaded the complete local modular model through CrossEncoder, with trust_remote_code=False and offline-only inference. The model files and classifier head were preserved.

Across all six configurations and both repeats:

- All 100 candidate IDs were retained in every call.
- Every returned score was finite.
- Top-100 and top-10 orders matched the CPU batch-1 reference on all five topics.
- Repeated top-10 orders were unchanged.
- The largest CPU/batch/MPS score difference was approximately **0.0000055**.

This is a numerical/resource consistency check, not a relevance-quality result.

## Recommendation before a full evaluation

Ettin-32M is a feasible separate quality experiment on this Mac using **MPS, float32, SDPA, batch8, 512-token inputs**, with one reranker worker at a time. It takes modest disk space and stayed within the pilot memory budgets, but the observed swap increase and speed cost matter on an 8-GB machine. CPU batch4 is a tested fallback at about 2.01 s median reranking time.

The next authorized stage would be a quality comparison on the fixed candidates against current MiniLM and saved fusion. That stage has **not** been started. No quality improvement is claimed from this resource pilot. No model has been promoted into Streamlit.

## Reproducing and interpreting the artifacts

protocol.json fixes model, inputs and resource settings. baseline_protocol.json fixes the matched existing-model control. candidate_pairs.json is a local ignored input cache containing just the five query texts and 500 paper records. cpu_batch*.json and mps_batch*.json preserve all timings, memory counters and raw per-paper scores. minilm_control_*.json preserves the matched baseline. summary.json aggregates speed/memory and numerical checks; run_status.json records subprocess status. Model files and the isolated environment are ignored by git.

The overlay depends on the original environment for shared Torch/ST packages; copying the overlay alone is not a portable environment. To recreate it, create a fresh Python 3.11 venv, add the existing neural site-packages path via its own .pth file, and install requirements-overlay.txt only in that new environment. Keep the original environment unchanged. Worker loading is offline after the pinned download. run.py and run_baseline.py intentionally refuse to overwrite completed measurements.

preservation.json verifies the original source and saved runs. Only three new .gitignore entries were intentionally added for this pilot. Apps, retrieval models, indexes, existing experiment results and baseline weights remain unchanged.
