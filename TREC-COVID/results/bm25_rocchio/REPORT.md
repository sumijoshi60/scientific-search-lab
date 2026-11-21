# BM25 with Rocchio-style feedback: one exploratory experiment

This is a weighted-BM25 adaptation of positive feedback. It averages TF-IDF vectors from BM25 top5 results, filters common words/single letters, keeps up to20 novel terms plus original allowed features, and assigns feedback total mass equal to20% of the original token count. Original BM25 token counts stay intact. No index refit or parameter sweep.

| Method | nDCG@10 | Recall@100 | MRR@10 | Indicative mean retrieval ms |
|---|---:|---:|---:|---:|
| bm25_control | 0.575544 | 0.093714 | 0.758000 | 632.4 |
| expanded | 0.608306 | 0.109291 | 0.765389 | 2734.6 |

## Paired differences: expanded minus reference

- Versus bm25, nDCG@10: +0.032762; bootstrap95% [0.010855805489652138, 0.055947080876846696]; 28 wins / 6 ties / 16 losses.
- Versus bm25, Recall@100: +0.015577; bootstrap95% [0.01070874658928572, 0.021052298484629223]; 39 wins / 7 ties / 4 losses.
- Versus bm25, MRR@10: +0.007389; bootstrap95% [-0.05733333333333333, 0.06794583333333332]; 7 wins / 35 ties / 8 losses.
- Versus tfidf, nDCG@10: +0.209102; bootstrap95% [0.12287497830106311, 0.29345285748373273]; 36 wins / 3 ties / 11 losses.
- Versus tfidf, Recall@100: +0.028854; bootstrap95% [0.020377283543063607, 0.037394776622085006]; 44 wins / 0 ties / 6 losses.
- Versus tfidf, MRR@10: +0.191508; bootstrap95% [0.05266329365079365, 0.3231708333333333]; 22 wins / 18 ties / 10 losses.
- Versus rocchio, nDCG@10: +0.219452; bootstrap95% [0.12578225403883453, 0.31253333548946033]; 35 wins / 3 ties / 12 losses.
- Versus rocchio, Recall@100: +0.027884; bootstrap95% [0.017995493438241385, 0.03802605501308602]; 40 wins / 2 ties / 8 losses.
- Versus rocchio, MRR@10: +0.252254; bootstrap95% [0.10922083333333334, 0.3909140873015872]; 26 wins / 16 ties / 8 losses.
- Versus filtered_rocchio, nDCG@10: +0.193808; bootstrap95% [0.10491286482703732, 0.2824858746670826]; 34 wins / 4 ties / 12 losses.
- Versus filtered_rocchio, Recall@100: +0.024869; bootstrap95% [0.016228053726808158, 0.03343291705216339]; 44 wins / 0 ties / 6 losses.
- Versus filtered_rocchio, MRR@10: +0.179008; bootstrap95% [0.04352837301587301, 0.3081486111111111]; 21 wins / 19 ties / 10 losses.

## Examples

Query 33: What vaccine candidates are being tested for Covid-19?

Added: warp, cov, sars, antiviral, speed, vaccines, drugs, treatments, expeditiously, alleviate, review, noteworthy, therapy, repurposed, covers, exploited, mini, selected, response, searching.

- bm25_control: nDCG@10 0.540289; first judged-relevant rank 1; SARS-CoV-2 vaccines: 'Warp Speed' needs mind melds not warped minds.
- expanded: nDCG@10 0.507162; first judged-relevant rank 1; SARS-CoV-2 vaccines: 'Warp Speed' needs mind melds not warped minds.

Query 43: How has the COVID-19 pandemic impacted violence in society, including violent crimes?

Added: crime, homeopathy, proposition, offenders, social, reclassified, distancing, events, evd, impact, monica, zones, indianapolis, 47, intimate, 2018, outbreak, homicides, angeles, santa.

- bm25_control: nDCG@10 0.541258; first judged-relevant rank 2; Has COVID-19 Changed Crime? Crime Rates in the United States during the Pandemic.
- expanded: nDCG@10 0.526049; first judged-relevant rank 2; Has COVID-19 Changed Crime? Crime Rates in the United States during the Pandemic.

Query 42: Does Vitamin D impact COVID-19 prevention and treatment?

Added: deficiency, role, ascorbic, acetylcysteine, authors, zinc, supplementation, hypovitaminosis, deficient, correlation, data, levels, severity, status, testing, inflammation, plausibility, preventing, prevalence, associated.

- bm25_control: nDCG@10 0.881356; first judged-relevant rank 1; Does vitamin D deficiency increase the severity of COVID-19?.
- expanded: nDCG@10 0.675870; first judged-relevant rank 1; What is the role of supplementation with ascorbic acid, zinc, vitamin D, or N-acetylcysteine for prevention or treatment of COVID-19?.

Query 23: what kinds of complications related to COVID-19 are associated with hypertension?

Added: ras, risks, inhibitors, risk, column, prognosis, ace2, disparities, vulnerability, unfavorable, perspective, outcomes, disease, severe, worse, questions, status, use, patients, dealing.

- bm25_control: nDCG@10 0.718827; first judged-relevant rank 1; Is Hypertension a Real Risk Factor for Poor Prognosis in the COVID-19 Pandemic?.
- expanded: nDCG@10 0.966873; first judged-relevant rank 1; Is Hypertension a Real Risk Factor for Poor Prognosis in the COVID-19 Pandemic?.

## Limits and reproduction

All50 queries were previously inspected. Query-bootstrap intervals (5000 draws,seed20261116) are exploratory and unadjusted; shared-paper dependence forms one connected group, preventing meaningful cluster-bootstrap estimation. This is not an independent final test. Unjudged papers are not known irrelevant. Extreme examples were selected post hoc.

Latency is summed across isolated stages to avoid simultaneously loading both large indexes: first BM25 retrieval + TF-IDF feedback construction + second weighted BM25 retrieval. Loading, saving and assessment are excluded. The stages are sequential, so timings are indicative, not a controlled interleaved speed comparison. Original model files, earlier results and Streamlit remain unchanged.

Fresh baseline rankings reproduced historical BM25. Expanded rankings replayed after reloading BM25. TF-IDF matrix hash was checked before/after feedback; original model and all protected artifact hashes were verified.

Reproduction: run this script in a fresh project copy without results/bm25_rocchio; it refuses to overwrite the completed experiment. model_spec.json,stop_words.json,feedback_traces.jsonl and source hashes freeze the method. Weighted scoring of a saved trace uses bm25_rocchio.weighted_search; new-query feedback requires the two stages.
