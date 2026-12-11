# Full 50-question original versus unique-publication comparison

All 50 accepted new questions were run through both fixed versions. The original version, its records and earlier reports remain saved. This is an exploratory follow-up using AI judgments and the first valid result under the fixed one-retry/fallback policy; it is not a fresh independent or human-validated blind test.

Primary quality stable-collapses the original complete ranking into unique publications before taking its top 10, so the quality control represents a cheap display-only deduplication alternative. Actual duplicate-filled display counts are reported separately. Each publication receives relevance credit once. Both variants and judging phases share the same expanded pool.

## Quality after the evidence review

| Stage | Original publication nDCG@10 | Unique route nDCG@10 | Original MRR@10 | Unique MRR@10 | Duplicate slots among 500 raw top-10 positions: original / unique |
|---|---:|---:|---:|---:|---:|
| bm25 | 0.3418–0.4346 | 0.3418–0.4346 | 0.7172–0.7172 | 0.7172–0.7172 | 69 / 0 |
| minilm | 0.5094–0.6535 | 0.5021–0.6728 | 0.8772–0.8772 | 0.8633–0.8742 | 97 / 0 |
| haiku | 0.5843–0.7692 | 0.6000–0.7993 | 0.9800–0.9800 | 0.9867–0.9867 | 111 / 0 |

These are exact missing-label completion bounds, not confidence intervals. Unknowns outside the top 10 can affect IDCG. The bounds omit AI-label errors and papers outside this pool. No corpus-wide Recall@100 is claimed.

## Shared-label paired differences (unique minus original)

| Stage | nDCG@10 difference bounds | MRR@10 difference bounds |
|---|---:|---:|
| bm25 | 0.0000–0.0000 | 0.0000–0.0000 |
| minilm | -0.0124–0.0328 | -0.0138–-0.0030 |
| haiku | 0.0120–0.0339 | 0.0067–0.0067 |

A paired interval crossing zero does not establish an accuracy improvement or deterioration. Per-query wins/losses use only interval-decidable signs; no midpoint or best-subset selection is used.

## Secondary actual-display quality

This secondary view retains the original screen positions and gives later occurrences of the same publication zero additional relevance gain. It does not backfill the original top 10. The publication-pool ideal ranking is identical to the primary metric; zero placeholders are used only inside the calculation, never saved as qrels.

| Stage | Original actual-display nDCG@10 | Unique actual-display nDCG@10 | Original MRR@10 | Unique MRR@10 |
|---|---:|---:|---:|---:|
| bm25 | 0.2971–0.3830 | 0.3418–0.4346 | 0.7144–0.7144 | 0.7172–0.7172 |
| minilm | 0.4321–0.5586 | 0.5021–0.6728 | 0.8720–0.8720 | 0.8633–0.8742 |
| haiku | 0.4960–0.6639 | 0.6000–0.7993 | 0.9800–0.9800 | 0.9867–0.9867 |

## Latency and cost

| Variant | Mean | Median | P95 | Maximum | Recorded generation cost | Retries / fallbacks |
|---|---:|---:|---:|---:|---:|---:|
| reference | 3.999 s | 3.960 s | 4.534 s | 5.304 s | $0.0619487 | 0 / 0 |
| deduplicated | 4.077 s | 3.986 s | 5.052 s | 5.448 s | $0.0621500 | 0 / 0 |

Timing is the recorded warmed uncached backend latency with Compare disabled; initialization, browser rendering and checkpoint I/O are excluded as documented by the runner. Provider variability and local conditions can affect timing. Costs are estimates from returned usage, not invoice claims.

## Evidence amendment

{
  "original_pairs": 2479,
  "after_pairs": 2541,
  "previous_known_dictionaries_preserved": 2104,
  "previous_unknown_pairs_resolved": 3,
  "added_pairs": 62,
  "newly_added_graded_pairs": 62,
  "before_unknown_pairs": 375,
  "after_unknown_pairs": 372,
  "new_grade_counts": {
    "2": 12,
    "0": 24,
    "1": 29
  }
}

Before/after judging metrics were recomputed from identical saved rankings. Every previously non-null dictionary is unchanged; newly surfaced unjudged publications stay unknown if available evidence is insufficient. Known alias disagreements remain unknown, never resolved by taking the largest grade. No reranking or tuning occurred during judging/recomputation.

The before/after bound details, per-query duplicate audits, agreeing-alias propagation and conflict records, decision counts, secondary corpus-ID sensitivities, input hashes and protection verification are in comparison.json.
