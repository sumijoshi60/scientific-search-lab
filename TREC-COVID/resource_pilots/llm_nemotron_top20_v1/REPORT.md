# ENG-29 five-query LLM reranking pilot

**Promising quality gains on this small sample, with reliability and input-order sensitivity concerns. Current best and Streamlit remain unchanged.**

Gemma was attempted first as proposed, but its Google AI Studio shared free pool returned HTTP429 on all three bounded attempts. No Gemma rankings were produced. The previously researched free Nemotron alternative was then run as a separate, explicitly fixed-model pilot; results from the two models were not mixed.

## Executed experiment

Fixed model `nvidia/nemotron-3.5-super-vl:free`, returned provider `Nvidia`. Queries1,12,25,38,50 were the same predetermined resource-pilot IDs. For each query, use the current best75% Ettin-68M /25% BM25 fusion top 20 original titles/full available abstracts. No model weights or new packages were installed. No qrels, grade values or metric scores were sent to the API.

One fixed instruction asked for a JSON permutation of 20 opaque identifiers only, with no scientific answer, explanations or external tools. IDs were assigned with a fixed random seed so their numbering did not encode original rank. Generation requested temperature0, seed20261126, extended reasoning disabled, max1024 output tokens. Current model metadata advertised zero prompt/completion pricing; requests required zero maximum prices and disabled provider/model fallbacks. No paid fallback, credits purchase or provisioning occurred.

Ten predetermined calls were made: five in the current-best input order (the designated primary result), then the same five with input order reversed (sensitivity only). Never choose whichever order scores better. Keep original ranks21–100 unchanged. Validate exact20-ID membership, uniqueness, completed output and JSON shape.

## Primary quality: same five queries

| System | Queries | nDCG@10 | Recall@100 | MRR@10 |
|---|---:|---:|---:|---:|
| Current best68M/BM25 fusion | 5 | 0.6915 | 0.0798 | 0.7500 |
| Current best + Nemotron top 20 | 5 | 0.7714 | 0.0798 | 1.0000 |
| Historical hybrid + TinyBERT | 5 | 0.5890 | 0.0637 | 1.0000 |

Primary nDCG gain: **+0.0799**; **2 wins /1 tie /2 regressions**. First judged-relevant paper appeared at rank1 for all five primary outputs, so MRR rises0.7500→1.0000. Recall@100 stays identical to current best because no candidate is added or removed. TinyBERT is a historical different-candidate pipeline, so its numbers are a system reference, not a controlled isolation of the reranker.

**These are five-query averages. Do not compare0.7714 with our all-50 best 0.8336; the query sets differ.** Our current best on these same five queries is 0.6915. All topics were reused previously; this pilot does not establish an overall gain, and no new full 50 evaluation was run.

| Query | Original question | Current best nDCG@10 | LLM primary | Difference | Top 20 ideal ceiling |
|---|---|---:|---:|---:|---:|
| 1 | what is the origin of COVID-19 | 0.4607 | 0.6637 | +0.2030 | 0.7819 |
| 12 | what are best practices in hospitals and at home in maintaining quarantine? | 0.3443 | 0.5741 | +0.2298 | 0.8245 |
| 25 | which biomarkers predict the severe clinical course of 2019-nCOV infection? | 1.0000 | 1.0000 | +0.0000 | 1.0000 |
| 38 | What is the mechanism of inflammatory response and pathogenesis of COVID-19 cases? | 1.0000 | 0.9682 | -0.0318 | 1.0000 |
| 50 | what is known about an mRNA vaccine for the SARS-CoV-2 virus? | 0.6525 | 0.6510 | -0.0015 | 0.7819 |

Top 20 ideal ceiling means the highest nDCG achievable by perfectly arranging only those20 candidates under supplied judgments. It does not indicate expected model performance; missing grade2 papers outside this top 20 cannot be recovered by this experiment.

## Concrete improvements and regressions

- **Quarantine practices (query 12):** nDCG 0.3443→0.5741. “The psychological impact of quarantine and how to reduce it” (nyan7jnt, grade1) moves11→1; “Addressing the Gaps in Preparation for Quarantine” (hdbbgee2, grade2) moves8→2. The unjudged stockpile-maintenance paper e4sshkgk moves1→20. Observed output places quarantine-specific evidence ahead of general facility-maintenance text. This explains the metric improvement, without claiming access to internal model reasoning.

- **Origins (query 1):** nDCG 0.4607→0.6637. “Tracking the origin of early COVID-19 cases in Canada” (kgifmjvb, grade0) moves1→17; “Zoonotic origins of human coronavirus2019…” (75773gwg, grade2) moves16→2. This better matches the global-origin question under the supplied judgments.

- **Inflammation/pathogenesis (query 38):** nDCG 1.0000→0.9682. The first result remains relevant, but one grade1 paper enters the top 10 in place of a grade2 paper. This shows why MRR can remain perfect while graded nDCG worsens.

- **mRNA vaccines (query 50):** nDCG 0.6525→0.6510, a small regression. First result and binary recall are unchanged. A different ordering of relevant grades slightly lowers the top 10 score.

## Reliability and input-order sensitivity

**9 of 10 outputs passed validation.** The primary five all passed. Reversed query 12 returned D001 twice and omitted D013, so it was rejected. No auto-repair, retry-until-valid, silent original-ranking fallback or relevance score was substituted. The failure is retained in invalid_output_details.json and the raw response. This10-call sample does not establish a production error rate.

All four comparable primary/reversed rankings differ. The top-ranked paper changes in three of four queries; top 10 set overlap is5–9 papers. The seed and requested temperature were held fixed, but request order also differs and no identical-prompt repeat was run, so this is observed input-order/run sensitivity rather than a clean estimate of position bias alone.

| Query | Same top 1? | Top10 IDs in common | Discordant top 20 pairs /190 | Primary nDCG | Reversed nDCG |
|---|---|---:|---:|---:|---:|
| 1 | False | 8 | 35 | 0.6637 | 0.7187 |
| 12 | Not comparable: invalid output | — | — | — | — |
| 25 | False | 5 | 79 | 1.0000 | 0.9337 |
| 38 | False | 6 | 63 | 0.9682 | 0.9633 |
| 50 | True | 9 | 16 | 0.6510 | 0.6588 |

For a fair sensitivity comparison on only the four valid paired topics (1,25,38,50), current best nDCG is 0.7783, primary LLM 0.8207 and reversed LLM 0.8186. These are four-topic means; the invalid query 12 is explicitly excluded from this secondary comparison. Do not compare the four-topic reverse mean with the five-topic primary mean.

## Cost and latency

Nemotron made 10 calls and reported **$0 total cost**, using 61,070 prompt tokens and 1,260 completion tokens (including the rejected output). Reasoning token usage was0 in recorded responses.

Added API stage: mean **1.410s**, median 1.457s, maximum 1.656s across 10 calls. This includes HTTP request, hosted inference, response parsing/validation and local response persistence. It excludes the original retrieval, PostgreSQL and Ettin pipeline because candidates came from saved rankings. **This is not full search latency**, and it does not show that the search meets1.5 seconds. No live pipeline timing or new memory benchmark was performed.

Gemma availability is recorded separately:3 rejected calls with zero successful model outputs, including one30-second backoff in the bounded continuation. Those failed-provider delays are not hidden inside Nemotron latency or treated as Gemma quality results. Authenticated quota metadata reported50 remaining both before and after the calls; it is an account counter, not evidence that no inference was sent. Raw successful responses and usage logs are the request evidence.

## Verification and recommendation

All valid outputs retain exact top 20 membership and original positions21–100. Library metrics agree with direct arithmetic for every evaluated query. 184 pre-existing source/results files in the Nemotron snapshot remain unchanged. No key was included in saved prompts/responses or tool output; .env.openrouter remains ignored and private. Full prompt payloads and public-corpus fixtures remain local and Git-ignored, with hashes recorded. Streamlit, SciFact, existing indexes and saved versions were not changed.

Keep the current best. The pilot is promising enough to consider a separate larger fixed-protocol experiment, but first agree on invalid-output handling and stability checks. Any live version would need explicit validation/fallback reporting and complete-request speed measurement. Do not claim that the LLM has beaten our all 50 best on the basis of this pilot.

Saved files: protocol.json, model_metadata.json, attempts.json, responses/, primary_rankings.tsv, reversed_rankings.tsv (four valid queries only), evaluation.json, comparison.json, examples.json, invalid_output_details.json, verification.json and source_manifest.json. No new inference is required to reproduce metric calculation.
