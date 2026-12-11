# PostgreSQL as the current index-building source

The active TREC-COVID BM25 and semantic indexes were rebuilt directly from PostgreSQL. Hybrid and TinyBERT use those rebuilt indexes; PostgreSQL also supplies candidate paper contents. Original corpus files, indexes, models and past experimental results remain saved.

## What changed

Before: imported corpus file → index builders → local BM25/semantic indexes → database paper lookup → reranking.

Now: PostgreSQL repeatable-read batches → local BM25/semantic indexes → database paper lookup → reranking.

The database has a canonical content fingerprint over ordered source-row, ID, title, abstract and metadata records. Both builders stream and verify all 171,332 records against that fingerprint and ID ordering. Their manifests carry the same database revision. Search validates that identity before using the new bundle; it does not validate the imported corpus file. The same original BM25 recipe, static semantic encoder, RRF parameters and TinyBERT model are retained. No relevance judgments are used during index building.

## Build and equivalence

| Index | Records | Build time | Peak process RSS | Additional saved index |
|---|---:|---:|---:|---:|
| bm25 | 171,332 | 48.1 s | 1.45 GiB | 319.0 MiB |
| semantic | 171,332 | 207.7 s | 1.63 GiB | 672.2 MiB |

All 10/10 index data artifacts are byte-for-byte identical to the original index data. The old indexes were read only by the post-build comparison, never used as rebuild inputs. Build provenance and manifests are separate from the original file-built versions.

## Quality and current request times

| Method | nDCG@10 | Recall@100 | MRR@10 | Warm median | p95 | Maximum |
|---|---:|---:|---:|---:|---:|---:|
| bm25 | 0.575544 | 0.093714 | 0.758000 | 64.9 ms | 71.6 ms | 210.5 ms |
| semantic | 0.445440 | 0.071857 | 0.611556 | 206.9 ms | 209.2 ms | 213.9 ms |
| hybrid | 0.625495 | 0.099606 | 0.864000 | 282.8 ms | 312.0 ms | 322.3 ms |
| tinybert | 0.684125 | 0.099606 | 0.956667 | 686.9 ms | 780.7 ms | 1042.9 ms |

All 50 official queries × four methods matched every saved top-100 ID, order and score. Maximum absolute score difference: 0. Metrics were recomputed using the existing ir_measures harness. These previously reused topics provide regression/exploratory evidence, not an independent final test.

Latency measures warmed normal top-10 engine requests, including database checks, lookups and worker communication. Initial preparation and browser rendering are excluded. Compare was unused. TinyBERT still reranks 100 candidates. Each method ran all 50 queries once; a separate top-100 request verified the full list. These timings are comparable in scope to the earlier storage integration run, but small run-to-run differences are not evidence of a speed improvement.

## Independent source and application checks

The source-independence audit denies open/stat access to the old corpus, original BM25 model and both old indexes in the parent interpreter and all its Python workers. BM25, semantic, hybrid and TinyBERT prepared and returned results successfully. The legacy neural worker did not start, and no full file paper cache was loaded. Original assets were never renamed or deleted to perform this test.

Regression tests cover content/order fingerprints, database/index mismatch rejection, snapshot cleanup, readiness reuse and worker restart, preparation failure, original/indexed switches and Compare behavior. See `tests.log` for the final test outcome.

## Scope and fallback

This activates the database-built route for normal indexed BM25, semantic, hybrid and TinyBERT. The original TF-IDF/feedback experiments and Compare retain their historical file-built paths. Unchecking PostgreSQL storage restores file-backed search; turning off the indexed BM25 option selects the original BM25 implementation. The result caption identifies the index build source.

Model weights and index arrays remain local files; a database is the paper-data source, not a replacement for those assets. Imported files remain archives/fallback inputs. Query records, relevance judgments and saved evaluation results also remain files. Database paper edits require verification and matching new indexes; this fixed-corpus lab does not implement automatic incremental indexing.

## Evidence

- `database_source.json`: database-only fingerprint and source revision.
- `bm25_build.json`, `semantic_build.json`: direct database build provenance and resources.
- `artifact_comparison.json`: exact new/original artifact checksums.
- `postgres_verification.json`, `postgres_lifecycle.json`: all-query ranking/metric/timing and resource checks.
- `source_independence.json`, `input_guard/sitecustomize.py`: blocked-file runtime audit.
- `tests.log`, `preservation.json`, `protocol.json`: regression and reproducibility evidence.

Final checks: all eight regression tests passed. The app was switched to the new engine; its result caption now identifies the index build source. SciFact and Country Search were not changed.
