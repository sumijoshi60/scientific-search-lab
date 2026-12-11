# Original50 publication-level comparison

All50 original TREC-COVID queries reuse the preserved final saved rankings. No searches, model/API calls or new relevance judgments were made.

Late filtering keeps the first occurrence of each publication in the original complete100-record ranking, then fills the displayed top10 from that saved list. Early filtering uses the current saved unique-papers route. Each publication earns credit once in both routes.

Agreeing supplied alias grades provide one publication grade. Every known-grade disagreement and entirely unjudged returned publication stays unresolved (domain0/1/2); no maximum grade is selected. These derived analysis labels do not replace official qrels or the earlier official document-ID report.

| Metric | Remove duplicates at the end | Current early unique-papers route |
|---|---:|---:|
| nDCG@10 | 0.8057–0.8703 | 0.8158–0.8771 |
| MRR@10 | 0.9767–1.0000 | 0.9667–1.0000 |
| Pooled publication Recall@100 | 10.32%–16.41% | 12.41%–20.01% |

Ranges are exact missing-grade completion bounds conditional on the shared pool, not statistical confidence intervals. The pool contains supplied judged publication groups and both returned sets; relevant unjudged papers elsewhere in the corpus are outside this calculation.

## Paired differences: early minus late

| Metric | Shared-label difference bounds |
|---|---:|
| nDCG@10 | -0.0180–+0.0350 |
| MRR@10 | -0.0333–+0.0233 |
| Recall@100 | +1.74–+4.39 percentage points |

A difference interval crossing zero does not establish which route is better under unresolved grades. Per-query wins are classified only when the shared-label difference has a definite sign; midpoints are not used.

## Available result depth and duplicates

Late filtering has 80.58 distinct publications on average, range 63–94, from its saved100 records. The early route has100 per query. Both provide10 distinct displayed papers. Late filtering cannot refill to100 distinct papers without retrieving/reranking additional records, which this saved-ranking comparison does not do.

Late publication candidate sets are subsets of the early route in 50/50 queries. This checks the actual saved sets rather than assuming containment. Where containment holds, early publication Recall cannot be lower under any shared relevance assignment; its larger candidate coverage is a genuine route difference.

The original raw top10 contained 103 repeated slots; both displayed top10 lists now have zero. The raw saved original100 contained 971 duplicate slots.

## Label coverage

Conflicting query–publication grades: 1101. Entirely unjudged returned query–publication groups: 1152. All remain unknown. Detailed labels, conflicts and collapse decisions are retained alongside this report.

## Timing and cost

No paid calls were made for this comparison. Existing backend measurements are reused, not remeasured:

| Saved backend | Mean | P95 | API cost,50 queries |
|---|---:|---:|---:|
| Original backend before final filter | 5.616s | 7.520s | $0.0549342 |
| Current early route | 5.896s | 7.943s | $0.0560229 |

Separately measured pure late-filter processing averaged 0.057ms per query (P95 0.081ms). This is an offline CPU operation measurement, not a new full-request latency result.

Both versions and all earlier official scores remain preserved. These repeatedly reused topics and one saved generative ranking per route/query are an exploratory comparison; missing-grade bounds do not account for assessor error or generative variability. No application default was changed.
