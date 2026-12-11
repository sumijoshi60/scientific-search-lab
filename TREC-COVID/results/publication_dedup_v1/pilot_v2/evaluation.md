# Publication deduplication pilot

Compared 5 explicitly selected queries: DRAFT-01, DRAFT-12, DRAFT-22, DRAFT-25, DRAFT-50.

Primary quality compares unique publications in both methods. The reference is a stable-collapse control produced from its complete saved ranking, rather than the original duplicate-filled display. Original-display duplicate slots are reported separately. No paper receives repeated relevance credit.

Known alias-label disagreements become unknown; they are not resolved by selecting the largest grade. Newly returned unjudged publications remain unknown. Both methods use the same expanded pool, so these bounds must not be compared directly with earlier reports that used a different pool or paper-ID unit.

| Stage | Reference nDCG@10 | Unique route nDCG@10 | Reference MRR@10 | Unique route MRR@10 | Original duplicate slots / new |
|---|---:|---:|---:|---:|---:|
| bm25 | 0.4021–0.5113 | 0.4021–0.5113 | 0.8000–0.8000 | 0.8000–0.8000 | 4 / 0 |
| minilm | 0.4966–0.6983 | 0.4739–0.7381 | 1.0000–1.0000 | 1.0000–1.0000 | 12 / 0 |
| haiku | 0.5475–0.8144 | 0.4841–0.8601 | 1.0000–1.0000 | 0.9000–1.0000 | 13 / 0 |

These are missing-label completion bounds, not confidence intervals. This is an exploratory follow-up using the existing AI judgments, with no new human validation or independent blind-test claim. No corpus-wide Recall@100 is claimed for this incomplete AI judgment pool.

## Timing and cost

Measurement inputs are preserved verbatim in evaluation.json. Timing summaries record coverage; historical and newly measured timings should be interpreted according to their recorded source.

- reference: mean total 4.421s; median 4.285s; n=5.
- reference recorded API cost: $0.0055311; complete known-cost coverage=True.
- deduplicated: mean total 3.992s; median 3.877s; n=5.
- deduplicated recorded API cost: $0.0058101; complete known-cost coverage=True.
