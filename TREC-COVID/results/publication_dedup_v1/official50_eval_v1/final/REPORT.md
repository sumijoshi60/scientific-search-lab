# Official50 TREC-COVID: original versus unique papers

Both fixed versions ran all50 original BEIR TREC-COVID questions afresh. These are the repeatedly used official topics, not the50 AI-authored DRAFT questions and not a newly independent holdout.

## Supplied-judgment quality

Primary scores use the exact returned corpus IDs and unchanged supplied judgments. No duplicate collapse, alias relevance transfer, new AI grades, max-grade selection or unknown-completion range is used. Linear grades0/1/2 score nDCG@10; positive grades>=1 score Recall@100 and MRR@10. The two -1 sentinel rows are omitted as in earlier evaluations. Unjudged IDs receive zero evaluation credit, which does not establish scientific irrelevance.

| Stage | Version | nDCG@10 | Recall@100 | MRR@10 | Duplicate top10 slots /500 | Duplicate top100 slots /5000 |
|---|---|---:|---:|---:|---:|---:|
| bm25 | reference | 0.6951 | 0.1230 | 0.9333 | 94 | 971 |
| bm25 | deduplicated | 0.6734 | 0.1136 | 0.9367 | 0 | 0 |
| minilm | reference | 0.7593 | 0.1230 | 0.8723 | 98 | 971 |
| minilm | deduplicated | 0.7489 | 0.1136 | 0.8717 | 0 | 0 |
| haiku | reference | 0.8667 | 0.1230 | 1.0000 | 103 | 971 |
| haiku | deduplicated | 0.8523 | 0.1136 | 1.0000 | 0 | 0 |

All reported primary values come from the established ir_measures providers, independently checked against direct arithmetic for every query and aggregate. Recall is relative to supplied positive document IDs, not every relevant paper in the corpus.

## Paired final-stage differences

| Metric | Unique minus original | Improved / tied / worsened queries |
|---|---:|---:|
| nDCG@10 | -0.014417 | 17 / 9 / 24 |
| Recall@100 | -0.009443 | 6 / 1 / 43 |
| MRR@10 | +0.000000 | 0 / 50 / 0 |

One fresh generation per version/query under the unchanged validation, one corrective retry and complete-MiniLM fallback policy. This paired observation does not remove generative/provider variability or reuse-of-topics bias.

## Latency and cost

| Version | Mean | Median | P95 | Maximum | Usage-priced API cost | Retries / fallbacks |
|---|---:|---:|---:|---:|---:|---:|
| reference | 5.616s | 5.420s | 7.520s | 8.471s | $0.0549342 | 0 / 0 |
| deduplicated | 5.896s | 5.470s | 7.943s | 13.494s | $0.0560229 | 0 / 0 |

Warmed uncached backend requests, Compare disabled. Initialization, browser rendering and separately measured artifact/checkpoint capture overhead are excluded as documented in the runner protocol. Costs are returned-usage price estimates; the provider invoice is authoritative. No paid warm-up, repeated quality-based requests or automatic production promotion.

## Publication identity diagnostics

The unique route retains the first highest-BM25-ranked matching record in each verified publication group. If that ID is unjudged but a different alias was judged relevant, the primary official evaluation still grants the returned ID zero credit. Conversely, the official document-ID denominator can count several aliases as separate relevant records. These effects are reported, not repaired by editing the answer sheet. Existing alias-grade disagreements are preserved.

Official alias-grade conflict groups across questions: 1101. Relevant original candidate IDs excluded while another verified alias was retained: 570.

Per-query alias-only positive matches, removed judged IDs and duplicate records are in comparison.json; no secondary relevance scores are substituted for the primary benchmark.

## Historical context

The preserved clearer-prompt historical report scored nDCG@10 0.8730, Recall@100 0.1230, MRR@10 1.0000. Its earlier latency is historical context only; the contemporaneous original-versus-unique run above is the main speed and quality comparison.

Preservation checks passed for 5998 original files and 28 frozen run inputs. Official qrels and earlier results remain unchanged.
