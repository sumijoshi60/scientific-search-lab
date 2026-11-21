# TinyBERT reranks hybrid top100: exploratory comparison

One fixed cross-encoder: ms-marco-TinyBERT-L2-v2, pinned pilot revision, CPU/float32/batch16, max512 paired tokens with only paper text truncated. Every existing hybrid top100 ID is retained. No blend with hybrid scores, no local training or parameter sweep. Ties in raw logits use original ID strings.

| Method | nDCG@10 | Recall@100 | MRR@10 | Historical/estimated pipeline ms |
|---|---:|---:|---:|---:|
| bm25 | 0.575544 | 0.093714 | 0.758000 | 628.4 |
| bm25_rocchio | 0.608306 | 0.109291 | 0.765389 | 2734.6 |
| hybrid | 0.625495 | 0.099606 | 0.864000 | 832.0 |
| tinybert | 0.684125 | 0.099606 | 0.956667 | 1248.2 |

## Paired differences: reranked minus reference

- Versus hybrid, nDCG@10: +0.058630; paired-query bootstrap95% [0.012250999344742589, 0.10581556201968453]; 31 wins/3 ties/16 regressions.
- Versus hybrid, Recall@100: +0.000000; paired-query bootstrap95% [0.0, 0.0]; 0 wins/50 ties/0 regressions.
- Versus hybrid, MRR@10: +0.092667; paired-query bootstrap95% [0.01333333333333333, 0.17800000000000002]; 9 wins/39 ties/2 regressions.
- Versus bm25, nDCG@10: +0.108580; paired-query bootstrap95% [0.059609745201680116, 0.15871661026429448]; 34 wins/2 ties/14 regressions.
- Versus bm25, Recall@100: +0.005891; paired-query bootstrap95% [-0.0013368803224127822, 0.012945450944544848]; 27 wins/3 ties/20 regressions.
- Versus bm25, MRR@10: +0.198667; paired-query bootstrap95% [0.11533333333333333, 0.28733333333333333]; 16 wins/33 ties/1 regressions.
- Versus bm25_rocchio, nDCG@10: +0.075819; paired-query bootstrap95% [0.01748830867649116, 0.13316480974212044]; 29 wins/2 ties/19 regressions.
- Versus bm25_rocchio, Recall@100: -0.009686; paired-query bootstrap95% [-0.01858901296129245, -0.0011709725699780207]; 19 wins/1 ties/30 regressions.
- Versus bm25_rocchio, MRR@10: +0.191278; paired-query bootstrap95% [0.0921111111111111, 0.2898374999999999]; 16 wins/32 ties/2 regressions.

## Examples

Query 46: what evidence is there for dexamethasone as a treatment for COVID-19?

- hybrid: nDCG@10 0.615689; first judged-relevant rank 1; Reducing dexamethasone antiemetic prophylaxis during the COVID-19 pandemic: recommendations from Ontario, Canada.
- bm25: nDCG@10 0.221011; first judged-relevant rank 5; Associations between immune-suppressive and stimulating drugs and novel COVID-19—a systematic review of current evidence.
- bm25_rocchio: nDCG@10 0.251883; first judged-relevant rank 5; Reducing dexamethasone antiemetic prophylaxis during the COVID-19 pandemic: recommendations from Ontario, Canada.
- tinybert: nDCG@10 0.788354; first judged-relevant rank 1; Routine antiemetic prophylaxis with dexamethasone during COVID-19: Should oncologists reconsider?.

Query 48: what are the benefits and risks of re-opening schools in the midst of the COVID-19 pandemic?

- hybrid: nDCG@10 0.598395; first judged-relevant rank 1; COVID-19 Related School Closings and Risk of Weight Gain Among Children..
- bm25: nDCG@10 0.881730; first judged-relevant rank 1; COVID-19 and the re-opening of schools: a policy maker’s dilemma.
- bm25_rocchio: nDCG@10 0.933746; first judged-relevant rank 1; COVID-19 and the re-opening of schools: a policy maker’s dilemma.
- tinybert: nDCG@10 0.465823; first judged-relevant rank 1; COVID-19 Related School Closings and Risk of Weight Gain Among Children..

Query 8: how has lack of testing availability led to underreporting of true incidence of Covid-19?

- hybrid: nDCG@10 0.920795; first judged-relevant rank 1; Evaluating the massive underreporting and undertesting of COVID-19 cases in multiple global epicenters.
- bm25: nDCG@10 0.558715; first judged-relevant rank 2; Changes in testing rates could mask the novel coronavirus disease (COVID-19) growth rate.
- bm25_rocchio: nDCG@10 0.791618; first judged-relevant rank 1; Changes in testing rates could mask the novel coronavirus disease (COVID-19) growth rate.
- tinybert: nDCG@10 0.441649; first judged-relevant rank 3; The need for COVID-19 research in low- and middle-income countries.

Query 23: what kinds of complications related to COVID-19 are associated with hypertension?

- hybrid: nDCG@10 0.858793; first judged-relevant rank 1; Hypertension in patients with coronavirus disease 2019 (COVID-19): a pooled analysis.
- bm25: nDCG@10 0.718827; first judged-relevant rank 1; Is Hypertension a Real Risk Factor for Poor Prognosis in the COVID-19 Pandemic?.
- bm25_rocchio: nDCG@10 0.966873; first judged-relevant rank 1; Is Hypertension a Real Risk Factor for Poor Prognosis in the COVID-19 Pandemic?.
- tinybert: nDCG@10 0.642315; first judged-relevant rank 1; Unusually Rapid Development of Pulmonary Hypertension and Right Ventricular Failure after COVID-19 Pneumonia.

Query 26: what are the initial symptoms of Covid-19?

- hybrid: nDCG@10 0.208294; first judged-relevant rank 2; Command Suicidal Hallucination as Initial Presentation of Coronavirus Disease 2019 (COVID-19): A Case Report.
- bm25: nDCG@10 0.407793; first judged-relevant rank 1; Command Suicidal Hallucination as Initial Presentation of Coronavirus Disease 2019 (COVID-19): A Case Report.
- bm25_rocchio: nDCG@10 0.413884; first judged-relevant rank 3; Command Suicidal Hallucination as Initial Presentation of Coronavirus Disease 2019 (COVID-19): A Case Report.
- tinybert: nDCG@10 0.728912; first judged-relevant rank 1; Hypogeusia as the initial presenting symptom of COVID-19.

Query 37: What is the result of phylogenetic analysis of SARS-CoV-2 genome sequence?

- hybrid: nDCG@10 0.312677; first judged-relevant rank 2; A Snapshot of SARS-CoV-2 Genome Availability up to April 2020 and its Implications: Data Analysis.
- bm25: nDCG@10 0.263205; first judged-relevant rank 2; Full genome sequence of the first SARS-CoV-2 detected in Mexico.
- bm25_rocchio: nDCG@10 0.263205; first judged-relevant rank 2; Full genome sequence of the first SARS-CoV-2 detected in Mexico.
- tinybert: nDCG@10 0.834563; first judged-relevant rank 1; Whole genome and phylogenetic analysis of two SARS-CoV-2 strains isolated in Italy in January and February 2020: additional clues on multiple introductions and further circulation in Europe.

## Verification, timing and limits

Recall@100 is identical to hybrid for all50 queries because candidate sets are exactly conserved. Negative/zero logits are retained. All5000 rankings reproduced after model reload. Established evaluation-library scores agree with independent arithmetic; historical control averages reproduce. Source, model and prior artifact hashes verified unchanged.

Fresh mean incremental reranking time: 416.1ms per100, including length accounting, tokenization, scoring, sorting and assembly. Total pipeline values add historical hybrid times, not a fresh controlled end-to-end benchmark. Model loading, saving, replay and evaluation excluded. 255/5000 paper inputs truncated at512 paired tokens; query retained.

Same50 previously inspected queries; exploratory, not an independent final test. Paired bootstrap5000 draws,seed20261116, unadjusted for repeated experiments. All queries form one shared-paper connected group, preventing meaningful cluster-bootstrap sensitivity. Unjudged papers are not known irrelevant. Model pretraining data overlap cannot be ruled out. No clinical-evidence verification is implied by relevance logits; only available title/abstract text is scored.

Separate live CLI: SciFact/.venv/bin/python TREC-COVID/search_reranked.py --query "what evidence is there for dexamethasone as a treatment for COVID-19?" --top-k 10. Existing Streamlit and defaults remain unchanged. Keep both environments and the pinned pilot checkpoint. Completed experiment refuses to overwrite outputs.
