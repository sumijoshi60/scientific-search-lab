# Full-text extension of the AI-judged evaluation

Verified full-text evidence resolved **200 of 578** previously unknown query–paper labels; **378 remain unknown**. The original 1,901 non-null judgment dictionaries are preserved exactly. All source judgments remain AI-only and have not been human validated.

All50 questions and all saved BM25, MiniLM and Haiku rankings are unchanged. This is a null-only evidence extension: no new search, reranking, retry, model/prompt change or API spending occurred. The relevance guides remain fixed; the evidence scope now additionally permits verified primary full text for the original null records.

## Before and after missing-label bounds

Ranges are exact pool-conditional bounds over the remaining unknown 0/1/2 labels, **not confidence intervals**. nDCG@10 uses linear gains and recalculates IDCG over the whole pooled label set. MRR@10 treats grades≥1 as relevant. Every new per-query and macro interval was checked to lie inside its original interval within1e-10. The bounds do not cover AI-label mistakes or documents outside the pool.

| Stage | Metric | Original bounds | Full-text extension bounds |
|---|---|---:|---:|
| bm25 | nDCG@10 | [0.3637, 0.4577] | [0.3686, 0.4483] |
| bm25 | MRR@10 | [0.7144, 0.7144] | [0.7144, 0.7144] |
| minilm | nDCG@10 | [0.5381, 0.6975] | [0.5473, 0.6817] |
| minilm | MRR@10 | [0.8720, 0.8720] | [0.8720, 0.8720] |
| haiku | nDCG@10 | [0.6304, 0.8232] | [0.6427, 0.8077] |
| haiku | MRR@10 | [0.9800, 0.9800] | [0.9800, 0.9800] |

Paired differences below use the same hypothetical labels within each query and average exact per-query bounds across all50 questions.

| Later − earlier | Metric | Original paired bounds | Full-text extension paired bounds |
|---|---|---:|---:|
| minilm_minus_bm25 | nDCG@10 | [0.1587, 0.2631] | [0.1644, 0.2551] |
| minilm_minus_bm25 | MRR@10 | [0.1576, 0.1576] | [0.1576, 0.1576] |
| haiku_minus_minilm | nDCG@10 | [0.0709, 0.1485] | [0.0756, 0.1471] |
| haiku_minus_minilm | MRR@10 | [0.1080, 0.1080] | [0.1080, 0.1080] |
| haiku_minus_bm25 | nDCG@10 | [0.2653, 0.3701] | [0.2730, 0.3636] |
| haiku_minus_bm25 | MRR@10 | [0.2656, 0.2656] | [0.2656, 0.2656] |

## Evidence and preservation

Every new non-null label has an exact quote of at most25 words, a unique block locator and a checked source-file SHA256. The extension uses 127 verified local full-text source files. Each supplied source matches its corpus paper's unique identity/version-verified binding and immutable retrieval-record hash; aliases may share a source without merging corpus identities. Unavailable, ambiguous or insufficient sources remain unresolved. New grades are not inferred from abstracts or citation/reference blocks. Original title/abstract grades remain unchanged, so the new judgment version combines those preserved grades with explicit full-text evidence for resolved nulls.

The frozen 670-file protection manifest was rechecked, including old code, all earlier labels, original comparisons and saved rankings. The baseline labels and ranking TSV retain their original hashes. Sources and input patch were checked unchanged during recomputation. patch_verification.json records source hashes, input/output hashes, pair counts and interval-nesting checks.

## Latency, cost and scope

Latency and cost fields are copied unchanged from the original saved comparison; they are not newly measured. There are no retry/cost changes and no secondary subset reselection or new point-score claims. The existing42-question conditional-reference result is left in its original report. No corpus-wide recall or human-validated accuracy is claimed.

Artifacts: ai_relevance_judgments_v2.json/csv, ai_qrels_v2.tsv (graded pairs only), ungraded_v2.csv, comparison_v2.json, per_query_metrics_v2.json/csv, patch_verification.json.
