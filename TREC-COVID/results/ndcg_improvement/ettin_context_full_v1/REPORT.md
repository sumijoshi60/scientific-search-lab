# Full 50-query Ettin context comparison

**Neither extension delivered a clear overall improvement over the current Ettin choices.** The 1,024-token version was essentially unchanged on average nDCG. Passage scoring gained a small amount over standalone Ettin but nearly matched the current fusion, while taking longer. Keep the current Streamlit options; the new versions remain separate experiments. The target above 0.90 was not reached.

## Fixed comparison

All four routes used the full 171,332-paper PostgreSQL-built corpus, the same newer title/abstract BM25 top 100 and original packaged query text. No candidate pool, model weights, queries, judgments or fusion weights were changed. The two context variants are standalone rerankers; no new context/fusion sweep was added.

- Current Ettin: MPS, float32, SDPA, batch 8, maximum 512 combined tokens.
- Current fusion: unchanged 75% Ettin / 25% BM25 weighted reciprocal-rank fusion, k=60.
- Longer input: same Ettin model, maximum 1,024 combined tokens, batch 4 to limit memory.
- Passages: title repeated with each overlapping abstract chunk, maximum 512 combined tokens, overlap 64 abstract tokens, 8-token budget margin, batch 8. Maximum raw passage logit becomes the original paper’s score. All abstract characters are covered, and the paper appears only once.

The existing isolated model environment and pinned snapshot were reused without new downloads or package installation. A full preflight checked all 5,000 query–paper pairs before GPU inference. All 50 topics are already reused exploratory evaluation queries, not a new held-out final test.

## Average quality

Metrics use the established ir_measures providers and direct arithmetic checks on every query. Supplied nonnegative integer relevance grades, linear nDCG gain, log2 discount and binary relevance >=1 match all prior runs; the two -1 sentinel judgments remain excluded.

| Version | nDCG@10 | Recall@100 | MRR@10 |
|---|---:|---:|---:|
| Current Ettin, 512 tokens | 0.8151 | 0.1230 | 0.9373 |
| Current 75% Ettin / 25% BM25 fusion | 0.8180 | 0.1230 | 0.9500 |
| Ettin, 1,024 tokens | 0.8150 | 0.1230 | 0.9373 |
| Ettin, overlapping 512-token passages | 0.8179 | 0.1230 | 0.9447 |

Recall is identical because the same 100 papers remain in every ranking. The 1,024-token version changes mean nDCG by only −0.00007 versus the 512 baseline. Passage scoring changes it by +0.00278, but remains almost identical to the existing fusion (difference −0.00009) and has slightly lower MRR. These tiny average differences should not be sold as a breakthrough.

| New variant vs current Ettin 512 | Queries better / tied / worse on nDCG | Mean difference | Exploratory paired-query 95% interval |
|---|---|---:|---|
| Ettin, 1,024 tokens | 1 / 47 / 2 | -0.00007 | -0.00051 to +0.00035 |
| Ettin, overlapping 512-token passages | 6 / 41 / 3 | +0.00278 | -0.00266 to +0.00920 |

Against the existing fusion, the 1,024-token version wins/ties/loses on 17/12/21 queries; passages on 18/12/20. Both paired-query intervals also include zero. The intervals are unadjusted and assume query resampling independence. These same topics have repeatedly informed model comparison; their shared-paper graph forms one connected group, so an independent cluster interval cannot be estimated. There is no independent confirmation of a gain.

## Complete warmed search latency

Four separate, serial 50-query runs measured actual requests, with two synthetic warmup searches before each run. Times include candidate retrieval, PostgreSQL paper lookup, model IPC, pair/passage construction, inference and aggregation/fusion. They exclude preparation and browser rendering. No cached query scores were served. One new evaluation model worker was active at a time; existing app/background resources were not forcibly closed.

| Version | Median s | Mean s | p95 s | Maximum s | Requests over 1.5 s | Preparation s |
|---|---:|---:|---:|---:|---:|---:|
| Current Ettin, 512 tokens | 2.522 | 2.615 | 3.278 | 4.072 | 50/50 | 16.34 |
| Current 75% Ettin / 25% BM25 fusion | 2.353 | 2.352 | 2.594 | 2.810 | 50/50 | 12.10 |
| Ettin, 1,024 tokens | 2.645 | 2.659 | 3.149 | 3.299 | 50/50 | 12.58 |
| Ettin, overlapping 512-token passages | 2.842 | 2.884 | 3.499 | 4.613 | 50/50 | 13.48 |

In this session the longer version costs about 0.12 s more at the median than its current standalone baseline, and passages about 0.32 s more. The actual standalone and fusion controls were themselves slower than earlier ~1.72 s measurements, despite identical code and outputs. Therefore the entire cross-session increase must not be attributed to the context changes. These are descriptive sequential local timings under the current machine state, with thermal/background/cache variation. The difference between standalone and fusion controls is run variation; the fusion arithmetic is negligible.

All 200 requests exceeded 1.5 seconds in this session. The tested context variants do not address the speed target. The 1,024-token comparison also changes batch size from 8 to 4, so it measures a practical memory-conscious configuration rather than isolating sequence length alone.

Worker memory stayed within the existing 2-GiB process-RSS and observed-MPS-driver guards. Process RSS peaked at about 458 MiB for the first standalone control and about 599 MiB for each later route. Observed MPS driver allocation was about 1.03–1.04 GiB. These counters overlap in unified memory and must not be added as independent totals; MPS samples after forwards are not continuous peak profiling and do not measure every existing app.

## Coverage and why the gain was small

- 449 of 5,000 inputs exceeded 512 combined tokens. Only 14 exceeded 1,024, so the longer cap recovered the complete input for 435 of the previously cut pairs.
- Passage scoring covered every original abstract character, scoring 5,480 pairs for 5,000 original candidates: 9.6% more pairs, up to 122 for a query and 5 passages for a paper. No passages were silently dropped.
- All 449 long-input scores changed under both methods. Actual neural forward width reached 1,024 in the longer run and stayed at or below 512 for passages. The larger context was genuinely used.
- Scores of the 4,551 inputs already fitting 512 stayed unchanged for whole 1,024 and differed by at most 0.000001 for passages. Their rank can still move when another paper’s score changes.
- Whole 1,024 changed complete top-100 order on 47 queries but top-10 order on only 6; nDCG changed on just 3. Many changes were outside the measured top ten or swapped papers with equal relevance grades.
- Passages changed top-100 order on 49 queries and top-10 order on 13; nDCG changed on 9. More text mostly affected relatively low-ranked candidates, rather than consistently fixing the leading results.

This supports a limited conclusion: truncation exists, but extending the input is not a major remaining top-10-quality improvement for this setup. It does not prove that long-context or passage methods are unhelpful in other datasets or configurations. Maximum aggregation can promote a paper because one isolated section scores highly, including papers outside the intended topic.

## Real examples

These are post-hoc illustrations of measured behavior, not query-specific rules or new tuning. Grades describe relevance under the supplied judgments, not whether a paper’s scientific claims are true. Unjudged remains distinct from grade 0.

**1,024 tokens: small gain on animal drug studies.** Query 5 improves from 0.6075 to 0.6142. The grade-2 paper “Antiviral Efficacies of FDA-Approved Drugs against SARS-CoV-2 Infection in Ferrets” (7h3rrea7, 673 full-pair tokens) moves from rank 7 to 5. This is the only query with a positive nDCG change from the longer cap.

**1,024 tokens: mask query worsens slightly.** Query 18 drops from 0.8406 to 0.8330. A grade-1 living-review record moves above its grade-2 counterpart, swapping ranks 3 and 4. The mortality-rates query also worsens slightly. The other 47 queries have unchanged nDCG, including some with different ordering among equally graded papers.

**Passages: causes of death improves.** Query 4 rises from 0.5789 to 0.6897. Grade-2 “Clinical characteristics of 82 cases of death from COVID-19” (jq0x08mw, 594 tokens) rises from rank 14 to 3; a related grade-2 record rises from 18 to 4. These displace lower-grade leading results. The current fusion still scores higher on this query at 0.6999.

**Passages: quarantine preparation improves.** Query 12 rises from 0.4433 to 0.4947. “Addressing the Gaps in Preparation for Quarantine” (hdbbgee2, grade 2, 566 tokens) moves from rank 4 to 1; whole 1,024 moves it to 2. This helps the first-relevant-result metric as well as top-10 quality.

**Passages: biomarkers worsens.** Query 25 falls from 1.0000 to 0.9337. A 611-token clinical-features record (wmlme0f4), carrying grade 0 for this topic, rises from rank 17 to 9. Previously leading highly judged biomarker papers move below the top ten. A high-scoring passage is not enough to establish correct overall topic relevance.

**Passages: outside-the-body survival worsens.** Query 15 falls from 0.2232 to 0.1872. A grade-0 579-token record about emergency departments outside Hubei (fv4qonnf) rises from 46 to 4, while the grade-2 “Viral survival” paper drops from 4 to 6. The geographic meaning of “outside” remains a mismatch, and the missing surface-survival candidates are unchanged.

### The mask-review paper that motivated the check

Paper 8ko7mmu3, the systematic review/meta-analysis of physical distancing, masks and eye protection, needs 747 tokens with the mask query. Whole 1,024 contains all of it but leaves the paper at rank 69. Its raw score changes only slightly (8.0797 → 8.0747). Passages increase its score to 9.3293 and move it to rank 28, still outside the top ten. Thus this paper contributes no new nDCG@10 gain. The coverage limitation was removed, but the model still did not rank it among its leading results. Raw score increases are not proof of better average retrieval.

### Per-query illustration scores

| Query | Current 512 | Current 75/25 fusion | 1,024 tokens | Passages |
|---|---:|---:|---:|---:|
| 5: what drugs have been active against SARS-CoV or SARS-CoV-2 in animal studies? | 0.6075 | 0.6421 | 0.6142 | 0.6075 |
| 50: what is known about an mRNA vaccine for the SARS-CoV-2 virus? | 0.6721 | 0.6721 | 0.6721 | 0.6721 |
| 49: do individuals who recover from COVID-19 show sufficient immune response, including antibody levels and T-cell mediated immunity, to prevent re-infection? | 0.6565 | 0.6867 | 0.6565 | 0.6994 |
| 18: what are the best masks for preventing infection by Covid-19? | 0.8406 | 0.8677 | 0.8330 | 0.8406 |
| 21: what are the mortality rates overall and in specific populations | 0.8669 | 0.8553 | 0.8643 | 0.8701 |
| 1: what is the origin of COVID-19 | 0.6908 | 0.5047 | 0.6908 | 0.6908 |
| 4: what causes death from Covid-19? | 0.5789 | 0.6999 | 0.5789 | 0.6897 |
| 12: what are best practices in hospitals and at home in maintaining quarantine? | 0.4433 | 0.3855 | 0.4433 | 0.4947 |
| 25: which biomarkers predict the severe clinical course of 2019-nCOV infection? | 1.0000 | 1.0000 | 1.0000 | 0.9337 |
| 15: how long can the coronavirus live outside the body | 0.2232 | 0.2820 | 0.2232 | 0.1872 |
| 34: What are the longer-term complications of those who recover from COVID-19? | 0.5115 | 0.6499 | 0.5115 | 0.5102 |
| 8: how has lack of testing availability led to underreporting of true incidence of Covid-19? | 0.4031 | 0.5112 | 0.4031 | 0.4044 |
| 46: what evidence is there for dexamethasone as a treatment for COVID-19? | 1.0000 | 0.9322 | 1.0000 | 1.0000 |
| 47: what are the health outcomes for children who contract COVID-19? | 1.0000 | 0.8604 | 1.0000 | 1.0000 |

## Recommendation and preservation

Keep the existing 512-token Ettin and 75/25 fusion choices in Streamlit. The 1,024 variant offers virtually no overall gain for its added work; passage scoring is a useful research comparison but does not improve the observed quality/latency trade-off over the current fusion. Both new configurations and full rankings remain saved separately for review. No app or model default was changed.

Checks passed for all 200 rankings and 20,000 score rows: unchanged candidate membership, finite scores, complete passage coverage for all 5,000 abstracts, pilot reproduction and numerical consistency on short inputs. Both current controls reproduced all saved IDs, order and scores exactly. The five-query context pilot reproduced exactly under both new full routes. All 326 protected pre-existing files remain unchanged, including Streamlit, SciFact source, prior models/indexes and existing results.

To try a standalone experimental route from the repository root, with project PostgreSQL running:

```sh
SciFact/.venv/bin/python TREC-COVID/search_ettin_context.py "what causes death from Covid-19?" --configuration passages512
SciFact/.venv/bin/python TREC-COVID/search_ettin_context.py "what are the best masks for preventing infection by Covid-19?" --configuration whole1024
```

The CLI uses the existing isolated Ettin worker and pinned local assets. Its one-shot startup includes cold preparation; it is not the warmed latency table or a new concurrent web service.

Artifacts: protocol.json fixes scope and settings; preflight.json records all input lengths and planned spans; method folders contain full ranking TSVs, per-query evaluation and fresh measurements; comparison.json records averages, timing and paired comparisons; examples.json includes grades, full input lengths and rank movements; diagnostics.json explains score/order changes; verification.json and source_manifest.json record reproducibility and preservation.
