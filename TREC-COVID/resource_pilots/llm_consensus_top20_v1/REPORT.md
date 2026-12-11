# Five-query LLM validation, retry, fallback and two-order fusion

Implemented as a separate experimental module and pilot. No Streamlit changes or full-50 evaluation were made. The current best search remains preserved.

## Outcome

All 20 live outputs passed validation on the first attempt. Two-order fusion improved descriptive ranking stability but did not meaningfully improve nDCG over the earlier single-call pilot, and was slower. Keep the validation/retry/fallback safeguards for future LLM work; do not promote this consensus version as a better live search yet. The small repeated-query sample does not establish an overall quality or reliability improvement.

## Fixed policy implemented

- Request strict JSON schema with one ranking array, exactly 20 known identifiers, required field and no extra properties. Also enforce uniqueness and full membership in application code. Provider schema support is checked; constraints are not silently removed.
- On an invalid ranking, allow exactly one corrective retry. It sees the original query/papers, failed output where available, allowed IDs and a validation message; no relevance judgments or metric scores. There is no automatic duplicate deletion, guessed insertion or retry-until-valid loop.
- If either input order remains invalid after its retry, return the original best ranking for the whole query. Every query, including any fallback, stays in evaluation and latency statistics. Transport/configuration failures stop this pilot for inspection instead of quietly reporting fallback-filled success.
- If both orders are valid, combine their top 20 ranks using equal-weight RRF:0.5/(60+rankA)+0.5/(60+rankB). Exact ties use the original best rank, then paperID. Original ranks21–100 never change.

Pure reusable implementation: `TREC-COVID/llm_consensus.py`. All inference used the same fixed free Nemotron model, same five queries1/12/25/38/50, same original titles/full available abstracts and same opaque-ID mapping as the first pilot. No new model downloads, package upgrades or paid calls.

## Test design

Main pair: current best input order plus its reverse. Diagnostic pair: a deterministic seeded shuffle plus its reverse. Two pairs per query gave20 initial API calls, with a hard limit of40 if every order needed its single retry. The main pair was designated before outputs or relevance evaluation; we did not choose the better-scoring pair per query.

The diagnostic comparison checks agreement between two independently constructed order-pair consensuses. A matched single-order comparison uses the primary and shuffled outputs from those same calls. This is more informative than merely swapping the same two lists before arithmetic fusion, which is symmetric by construction. One observation per prompt does not isolate position effects from provider nondeterminism.

## Quality: averages over the same five queries

| Version | nDCG@10 | Recall@100 | MRR@10 |
|---|---:|---:|---:|
| Current best Ettin-68M/BM25 | 0.6915 | 0.0798 | 0.7500 |
| Earlier single-call LLM pilot | 0.7714 | 0.0798 | 1.0000 |
| Fresh schema-validated single order | 0.7730 | 0.0798 | 1.0000 |
| Main two-order consensus | 0.7715 | 0.0798 | 1.0000 |
| Diagnostic two-order consensus | 0.7679 | 0.0798 | 1.0000 |

**Main consensus is 0.771456 versus previous single 0.771378:** a change of only +0.000079. Compared with the fresh single-order result 0.773017 it is slightly lower (-0.001560). Its gain over the current best on these five topics is+0.079961 (3 wins,1 tie,1 regression). It remains a small-sample gain from adding an LLM, not evidence that two-order fusion improves nDCG. All LLM variants have MRR 1.0 here.

Recall@100 is identical because all methods retain the same 100 papers. The current best is 0.6915 on these five queries; its all 50 average0.8336 belongs to a different query set and must not be compared directly with these pilot means. Existing ir_measures providers and independent direct arithmetic agree per query. Graded nDCG uses supplied0/1/2 linear gains; binary metrics use relevance>=1; unjudged papers receive no credit but are not proven irrelevant.

| Query | Current best | Earlier single | Fresh single | Main consensus | Diagnostic consensus |
|---|---:|---:|---:|---:|---:|
| 1 | 0.4607 | 0.6637 | 0.6718 | 0.7269 | 0.7220 |
| 12 | 0.3443 | 0.5741 | 0.5741 | 0.5110 | 0.4555 |
| 25 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 38 | 1.0000 | 0.9682 | 0.9682 | 0.9608 | 1.0000 |
| 50 | 0.6525 | 0.6510 | 0.6510 | 0.6586 | 0.6622 |

Examples:

- **Origins (query 1):** fresh single 0.6718→consensus 0.7269. The grade2 paper4dtk1kyh, “Origin of Novel Coronavirus (COVID-19): A Computational Biology Study using Artificial Intelligence,” moves3→1. This improves the graded gain near the top.
- **Quarantine practices (query 12):** fresh single 0.5741→consensus 0.5110. The grade2 “Addressing the Gaps in Preparation for Quarantine” paper hdbbgee2 moves2→3, while the grade0 “COVID-19 and quarantine orders: A practical approach” paper q49c71l1 moves3→2. Another grade2 paper sj4ohk38 moves9→14, leaving the top 10. Combining opinions can weaken a good individual ranking.
- **Biomarkers (query 25):** all main quality values remain1.0000 even though particular paper positions can change. Quality-score stability is not the same as identical paper order.

## Reliability

Observed live first-pass validity: **20/20**, versus9/10 in the prior JSON-object pilot. There were **0 retries,0 exhausted retries,0 main fallbacks and0 diagnostic fallbacks**. This does not prove a zero production failure rate or attribute the difference solely to schema mode; the samples are small and run at different times.

Seven offline tests passed. They include the real previous duplicate-ID response followed by a valid mocked correction, an always-invalid mock proving exactly two total attempts, a whole-query fallback despite one valid order, malformed/truncated/unknown/missing-ID rejection, independent fractional RRF arithmetic, tie behavior, tail preservation and fusion symmetry. Retry/fallback were exercised by injected failures, not by a live provider failure in this run.

## Stability

| Comparison across five queries | Same first paper | Mean top 10 overlap | Mean reversed pair relationships /190 |
|---|---:|---:|---:|
| Fresh single: original versus seeded shuffle | 4/5 | 7.4/10 | 35.2 |
| Consensus: main pair versus diagnostic pair | 4/5 | 8.4/10 | 25.8 |
| Fresh single: original versus reverse | 2/5 | 7.2/10 | 44.0 |

For the original-to-shuffle diagnostic, consensus increases top 10 agreement7.4→8.4 papers and reduces pair disagreements35.2→25.8. First-paper agreement stays4/5, so this check does not show a top 1 improvement. Every full top 20 order still differs between the two consensus pairs. We reduced some observed sensitivity, not eliminated it. Do not treat the more dramatic original/reverse single-order contrast as the same perturbation as the independent-pair consensus comparison.

## Added-stage latency and cost

| Measured stage | Mean seconds | Median seconds | Maximum seconds |
|---|---:|---:|---:|
| Fresh single primary, schema + validation | 5.825 | 2.468 | 16.300 |
| Main two-order request group + validation/fusion | 9.045 | 5.015 | 22.932 |
| Diagnostic two-order request group | 9.257 | 7.434 | 18.184 |

The earlier pilot API mean was 1.410 seconds under a different session/protocol. We cannot attribute the cross-session difference entirely to schema or fusion: this run contains individual slow calls of 16.3 and 16.7 seconds and no controlled backend profiling. Main group timings are actual sequential elapsed measurements, including requests, validation and fusion; they are not sums of unrelated sessions. Two calls increase work, but free-provider variability strongly affects these five observations.

Candidates were loaded from saved results. **These figures exclude original BM25 retrieval, PostgreSQL lookup, Ettin inference and browser rendering. They are added-stage timings, not full search latency.** No claim about a 1.5-second complete-search target is supported. Retry costs would add time when they occur; the live sample had no retries.

All 20 calls reported $0 cost. Total usage: 122,140 prompt tokens and 2,520 completion tokens. No paid or model fallback was enabled. Quota metadata after the run reported27 free requests remaining, but authenticated quota counters can update differently from the recorded request ledger. A future full 50 two-order comparison requires100 initial calls plus any corrective retries; quota/scheduling needs to be checked rather than starting it blindly.

## Preservation and next decision

All 222 protected pre-existing source/results files are unchanged. Exact membership, original tail21–100, transmitted schema and all four permutations were checked. The API key remains private; full public-corpus fixtures/payloads stay local and ignored by Git. No Streamlit edit/restart, full 50 run, model installation or replacement occurred.

Keep the current best. Validation plus bounded retry/fallback is a useful reliability safeguard for future LLM work. Two-order consensus has a modest stability benefit here, but essentially no quality gain over one call and a substantial latency penalty. Before a larger evaluation, choose whether to compare one-call-with-safeguards and two-call consensus as separate fixed variants, and plan the free quota. Never select variants per query using judgments.

Saved artifacts include protocol/model metadata, attempt ledger, raw responses, per-order validation records, pair results, all method ranking TSVs, evaluation/comparison JSON, examples, verification and source hashes. Metric evaluation can be repeated without new API calls in a fresh output location.
