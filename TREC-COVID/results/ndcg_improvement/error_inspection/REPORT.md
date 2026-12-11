# Diagnosis of the best TREC-COVID quality experiment

Inspected the saved new multifield BM25 + MiniLM + equal-weight rank-fusion run (mean nDCG@10 0.7796). No models, indexes, query inputs, scores, rankings or Streamlit settings were changed. No model inference or new quality trial was run. Tokenization used the existing local tokenizer without downloading anything.

## Main finding

The main observed headroom is ordering within the existing 100 candidates. In 47/50 queries those candidates contain enough supplied relevance grades for an ideal nDCG@10 of 1.0. Across all queries their oracle ceiling is 0.9888, versus the actual 0.7796. Missing-candidate headroom is 0.0112 and ordering headroom is 0.2092 of the total 0.2204 gap to 1.0. These are label-based diagnostics, not achieved scores or proof that a trained model can reach the ceiling. They concern top-10 quality, not finding all relevant papers.

Selected the eight lowest-scoring queries and the five largest regressions against the previous hybrid + TinyBERT, with overlap removed (11 queries). All 50 queries were checked for candidate ceilings, model-stage metrics and truncation.

| Query | New BM25 | MiniLM on same 100 | Final fusion | Previous hybrid + TinyBERT | Candidate ceiling | Truncated candidates /100 |
|---|---:|---:|---:|---:|---:|---:|
| 15: how long can the coronavirus live outside the body | 0.3039 | 0.1100 | 0.2187 | 0.2201 | 0.5039 | 10 |
| 12: what are best practices in hospitals and at home in maintaining quarantine? | 0.3839 | 0.2068 | 0.2965 | 0.4959 | 1.0000 | 7 |
| 11: what are the guidelines for triaging patients infected with coronavirus? | 0.3256 | 0.4498 | 0.4323 | 0.4676 | 1.0000 | 17 |
| 31: How does the coronavirus differ from seasonal flu? | 0.5190 | 0.3913 | 0.4511 | 0.3455 | 1.0000 | 2 |
| 9: how has COVID-19 affected Canada | 0.6431 | 0.1546 | 0.5090 | 0.2753 | 1.0000 | 4 |
| 3: will SARS-CoV2 infected people develop immunity? Is cross protection possible? | 0.3516 | 0.8705 | 0.5423 | 0.8959 | 1.0000 | 8 |
| 19: what type of hand sanitizer is needed to destroy Covid-19? | 0.5109 | 0.3958 | 0.5430 | 0.4174 | 0.9682 | 2 |
| 1: what is the origin of COVID-19 | 0.3674 | 0.6572 | 0.5440 | 0.3344 | 1.0000 | 5 |
| 18: what are the best masks for preventing infection by Covid-19? | 0.5851 | 0.9159 | 0.7533 | 0.9450 | 1.0000 | 13 |
| 24: what kinds of complications related to COVID-19 are associated with diabetes | 0.6747 | 0.7042 | 0.7681 | 0.9315 | 1.0000 | 16 |
| 43: How has the COVID-19 pandemic impacted violence in society, including violent crimes? | 0.5851 | 0.8136 | 0.7354 | 0.8568 | 1.0000 | 5 |

## 1. Equal fusion sometimes overrides a better MiniLM ranking

Query 3 asks whether infected people develop immunity and whether cross protection is possible. MiniLM scored 0.8705 on the new candidates, while fusion fell to 0.5423. BM25 alone was 0.3516.

- Grade-2 paper 01q4pu9k, “Cross-immunity between respiratory coronaviruses may limit COVID-19 fatalities”: BM25 rank 48, MiniLM rank 2, final rank 9.
- Grade-2 paper 8i1u1a9t, “Lack of cross-neutralization by SARS patient sera towards SARS-CoV-2”: previous rank 3, final rank 21.
- Grade-0 paper 2c4jk2ms, a renal-transplant case report: BM25 rank 5, MiniLM rank 18, final rank 2. Both its full available title/abstract (132 tokens) and the cross-immunity paper (279 tokens) fit the input. Truncation cannot explain these particular demotions/promotions.

The formula gives equal support to keyword ranks even when MiniLM disagrees. A paper moderately high in both lists can overtake one strongly favored by just one model. Masks show the same pattern: MiniLM 0.9159 versus fusion 0.7533. This does not mean MiniLM should always win: the underreporting query previously showed the reverse (MiniLM 0.5092, fusion 0.8268). A per-query oracle selecting whichever model scores best would leak labels and is not a valid improvement.

Proposed next experiment: compare a very small predeclared set of global fusion weights, including a MiniLM-heavier weight, with current equal fusion. Evaluate all 50 and report regressions and speed. No per-query weights, no narrative-based manual rules, and no guarantee of an average gain. This is the cheapest ordering experiment because saved rankings can be reused.

## 2. Both rankers sometimes confuse related words with the requested task

Query 12 asks for best quarantine practices. Its top result in BM25, MiniLM and final fusion is 0ojan1ey, “Impact of Home Quarantine on Physical Activity Among Older Adults Living at Home During the COVID-19 Pandemic.” The supplied grade is 0. Its abstract discusses physical activity programs, sedentary behavior and maintaining independence. It is related to quarantine but does not match the benchmark intent well enough to earn relevance credit. Final nDCG is 0.2965 despite 12 grade-2 candidates and an ideal candidate ceiling of 1.0.

Query 11 asks for triaging infected patients. Both models place two “Endocrine surgery ... Surgical Triage Guidelines” records at ranks 1 and 2; both have grade 0. The grade-2 “Simple, fast and affordable triaging pathway for COVID-19” (h1z8rg9p) is rank 3 in MiniLM but becomes rank 14 after fusion. The top two surgical papers are not truncated. This shows both task/intent confusion and fusion interference.

Possible next step after the fusion experiment: resource-check a stronger pretrained reranker on a small fixed sample before a full comparison. A new reranker could improve intent matching, but this evidence does not establish which model will help or whether it can meet 1.5 seconds. Current MiniLM fusion already takes 2.19 seconds median.

## 3. One weak query really needs better retrieval

Query 15: “how long can the coronavirus live outside the body.” Final nDCG is 0.2187. Its BM25 top 100 contain only 2 grade-2 papers out of 165 supplied grade-2 judgments, and even an oracle ordering of those 100 reaches only 0.5039. The low total coverage matters here because there are not enough high-grade candidates for the top 10.

The grade-0 “Transmission and clinical characteristics ... outside-Wuhan patients” (65kw5eof) goes from BM25 rank 8 to MiniLM rank 1 and final rank 1. Its abstract discusses patients outside Wuhan and the body of patients, not survival outside the human body. This is an observable word/intent mismatch; the neural model’s internal reason is not known. Its 347-token text is not truncated.

The grade-2 “Viral survival” (959w9sln) directly asks how long cold, flu and coronavirus survive outside the body. It is BM25 rank 87, MiniLM rank 3 and final rank 21, despite being only 23 tokens long. That demotion is fusion, not missing text. Other useful supplied grade-2 records are outside the new lexical top 1000 entirely, including “How long does Coronavirus survive on different surfaces?” (7ftq02ev), “Persistence of coronaviruses on inanimate surfaces and their inactivation with biocidal agents” (k9xhphpl), and “Aerosol and Surface Stability of SARS-CoV-2 as Compared with SARS-CoV-1” (mx1kfy4o).

Simply taking more of the same BM25 ranking is unlikely to solve this case: the top 200 contain 3 grade-2 papers, and the top 1000 only 5. Existing semantic retrieval also misses these examples near the top: k9xhphpl is semantic rank 951; the other two are absent from its top 1000. Therefore merely reinserting the existing semantic branch is not a demonstrated solution. A stronger semantic retriever or general-purpose query expansion is a more appropriate separate experiment than adding hand-picked words for query 15.

## 4. Truncation is real, but is not the universal explanation

The exact tokenizer boundary was inspected for all 5000 query/candidate pairs. 645 pairs (12.9%) exceed the current 512-token combined limit. The query is retained; only the document tail is removed. Of the 500 final top-10 entries, 43 are truncated. There are 77 explicitly grade-0 top-10 entries, of which 68 are not truncated. Unjudged entries are counted separately, not called known irrelevant.

A plausible affected example is query 18 and grade-2 paper 8ko7mmu3, “Physical distancing, face masks, and eye protection ... a systematic review and meta-analysis.” Its available title/abstract is 763 document tokens; only 495 fit beside this query. The removed 268 tokens include the comparison of N95 respirators with disposable surgical masks and the interpretation/conclusion. It moves from BM25 rank 6 to MiniLM rank 53 and final rank 15. This supports investigating passage scoring, but does not prove truncation caused that score. No counterfactual inference with an untruncated passage was performed.

Suggested later experiment: score structured passages or title plus selected abstract sections, preserving the full available evidence across passages. Compare against current truncation with fixed candidate membership and measure additional latency. Do not rerank every paper with many passages before checking cost and whether affected queries improve.

## 5. Short query text can omit benchmark intent

Query 9 is “how has COVID-19 affected Canada.” Its official narrative specifies infection counts and health outcomes, whereas the short question also sounds compatible with politics, food retail and economic effects. The model ranks a food-retail impact paper highly, but it has supplied grade 0 for this topic. Query 31’s narrative requires direct COVID-versus-flu comparisons; related seasonal studies alone can be grade 0. These are input/intent mismatches as well as model limitations, not evidence that the judgments should be overwritten.

The current controlled experiment uses only the original query text. Official narratives were read here for diagnosis only and were not fed to retrieval or reranking. Any future narrative-enriched experiment must be labeled as a different input setting; a real app could instead ask a user to clarify a broad question.

## Recommended order before implementation

1. Cheap, bounded global fusion-weight comparison using the saved rankings. This directly addresses observed cases where a useful MiniLM ranking was diluted. Preserve equal fusion and report every selected configuration, not only a winner.
2. If ordering remains poor, resource-check a stronger reranker, then a separate full comparison if feasible. Watch both graded quality and latency.
3. Try passage handling for truncated abstracts as a separate, measured experiment. Most observed false positives are not truncated.
4. Try stronger semantic retrieval or general query expansion for genuine candidate failures such as query 15. More candidates from the same keyword ranking is not the main overall need.

All proposed improvements are hypotheses, not implemented changes. The 50 topics remain reused exploratory evaluation data; no new held-out test has been created. No source defaults or saved rankings changed.

## Evidence and checks

summary.json records per-query gaps and stage scores. selected_papers.json records titles/abstracts, judgments and rank positions for the 11 inspected topics. tokenization.json records exact input lengths and omitted text for selected topics. selected_query_metadata.json preserves the official query narratives inspected. checks.json records agreement with all 50 previously computed library metrics and preservation of old and experimental sources. inputs_sha256.json records inspected input hashes.
