# Ettin-68M and fixed BM25 fusion: full 50 comparison

All 50 original TREC-COVID queries were run through live BM25 retrieval, PostgreSQL paper lookup and an isolated neural worker. This is an exploratory comparison on repeatedly reused topics, not an independent final test. Existing Streamlit options and all prior versions remain saved and unchanged.

## What changed

The new version uses the pinned Ettin-68M reranker instead of Ettin-32M. Both see the same BM25 top 100 papers and title/abstract text, capped at 512 tokens. The tested 68M uses MPS GPU batch 4; current 32M uses its existing batch 8. Both use float32 SDPA and four CPU threads. No model training, query-specific rules, new fusion-weight tuning, package upgrades or candidate expansion.

The fusion is rank fusion, not a weighted average of raw model scores: paper scores are proportional to 0.75/(60+neural rank) + 0.25/(60+BM25 rank). The saved implementation multiplies this expression by2, which leaves its order unchanged. It gives the neural order three times the influence of BM25 while allowing a strong lexical match to move up.

## Quality and latency

| Version | nDCG@10 | Recall@100 | MRR@10 | Mean request s | Median s | p95 s |
|---|---:|---:|---:|---:|---:|---:|
| Ettin-32M | 0.8151 | 0.1230 | 0.9373 | 2.422 | 2.387 | 2.756 |
| 75% Ettin-32M / 25% BM25 | 0.8180 | 0.1230 | 0.9500 | 2.422 | 2.388 | 2.756 |
| Ettin-68M | 0.8279 | 0.1230 | 0.9373 | 6.386 | 6.300 | 7.295 |
| 75% Ettin-68M / 25% BM25 | 0.8336 | 0.1230 | 0.9517 | 6.386 | 6.300 | 7.296 |

Observed highest nDCG@10: **75% Ettin-68M / 25% BM25**. Above0.90 reached: **False**.

The 68M fusion improves the observed nDCG average from 0.8180 to 0.8336 versus current 32M fusion (+0.0157, about 1.9% relative), at 6.386 versus 2.422 seconds mean request time (about 2.64 times as long). Its MRR improvement is very small (0.9500 to 0.9517). 68M standalone improves nDCG over 32M standalone, but leaves average MRR unchanged. Neither model meets the 1.5-second target in this session.

Recommendation: retain current 32M for the faster interactive option and save68M fusion as the highest-scoring experiment. The modest average quality gain, query regressions and interval crossing zero do not justify automatically replacing the app default. Fusion beats68M standalone on average but wins only 14 topics while regressing 20 (16 ties): a few larger gains outweigh more numerous smaller losses.

All four methods retain the same100 papers per query, so Recall@100 must be equal. A better reranker changes their positions rather than recovering papers absent from that candidate pool. nDCG rewards graded relevance near the top; MRR rewards an early first relevant paper. Values are unweighted averages across all 50 queries, including weak queries.

Supplied relevance grades0/1/2, linear graded gain/log2 discount, positive threshold>=1 for Recall/MRR, unjudged papers retained with zero evaluation credit; two supplied -1 sentinel rows omitted. Established ir_measures providers calculated the scores, independently checked by direct arithmetic for every query. An unjudged paper is not necessarily scientifically irrelevant.

## Where quality improves or regresses

- Ettin-68M versus Ettin-32M: mean nDCG difference +0.0128; wins/ties/regressions 24/13/13; exploratory paired-query 95% interval [-0.0080, +0.0334].
- Ettin-68M versus 75% Ettin-32M / 25% BM25: mean nDCG difference +0.0099; wins/ties/regressions 23/11/16; exploratory paired-query 95% interval [-0.0108, +0.0309].
- 75% Ettin-68M / 25% BM25 versus Ettin-32M: mean nDCG difference +0.0186; wins/ties/regressions 21/11/18; exploratory paired-query 95% interval [-0.0075, +0.0467].
- 75% Ettin-68M / 25% BM25 versus 75% Ettin-32M / 25% BM25: mean nDCG difference +0.0157; wins/ties/regressions 21/16/13; exploratory paired-query 95% interval [-0.0045, +0.0380].
- 75% Ettin-68M / 25% BM25 versus Ettin-68M: mean nDCG difference +0.0057; wins/ties/regressions 14/16/20; exploratory paired-query 95% interval [-0.0112, +0.0262].

Intervals use 5000 paired bootstrap draws and are unadjusted for repeated experiments. Shared-relevant-paper topics form one connected cluster, so a cluster interval cannot be estimated. These are descriptive uncertainty checks, not independent confirmation or a guarantee about future queries.

## Resource measurements

| Model | Preparation s | Mean reranking s | Peak worker RSS MiB | Observed MPS-driver MiB | Requests above1.5 s |
|---|---:|---:|---:|---:|---:|
| Ettin-32M | 14.33 | 2.339 | 531.3 | 1064.6 | 50/50 |
| Ettin-68M | 19.83 | 6.304 | 485.4 | 1064.6 | 50/50 |

75% Ettin-32M / 25% BM25 mean fusion-only time: 0.256 ms.

75% Ettin-68M / 25% BM25 mean fusion-only time: 0.323 ms.

Request times include live BM25 retrieval, PostgreSQL fetch, model-worker IPC, tokenization, reranking and final ordering. Each fusion time is actual elapsed time through the same request plus fusion; standalone/fusion share inference rather than representing two independent runs. Preparation (including two synthetic full 100 warmups) and browser rendering are excluded from warm request times. One50-query pass per model, serial32M then68M, on the same Mac; workload/thermal drift remains possible. Compare same-session values rather than old sessions under different load.

Memory is one worker, not the whole app. RSS and MPS counters overlap on unified memory and must not be added. MPS peaks are observed after forwards/load, not continuous high-water marks. Existing 2-GiB process/observed-driver guards were preserved.

## Real query examples

The cases below are selected after evaluation to illustrate gains and losses versus current 32M fusion. They were not used to change search rules. Positions are observed model outputs; we cannot establish the model's internal reasoning from these movements.

### Query 8: how has lack of testing availability led to underreporting of true incidence of Covid-19?

nDCG@10: 32M 0.4031; 32M fusion 0.5112; 68M 0.4362; 68M fusion 0.8048.

| Paper ID / title | Supplied relevance | 32M fusion rank | 68M rank | 68M fusion rank |
|---|---|---:|---:|---:|
| 17pav1bg — Covid-19: Lack of testing led to patients being discharged to care homes with virus, say auditors. | unjudged | 1 | 1 | 3 |
| hnbatlj0 — Evaluating the massive underreporting and undertesting of COVID-19 cases in multiple global epicenters | 2 | 11 | 10 | 1 |
| 42efk4s5 — Covid-19: Lack of testing led to patients being discharged to care homes with virus, say auditors | unjudged | 2 | 2 | 5 |
| kusqyumn — Underreporting of death by COVID-19 in Brazil's second most populous state | 2 | 5 | 9 | 2 |
| vq7k0gma — Estimating the true (population) infection rate for COVID-19: A Backcasting Approach with Monte Carlo Methods | 2 | 3 | 12 | 6 |
| 79gozr1p — Changes in testing rates could mask the novel coronavirus disease (COVID-19) growth rate | 2 | 4 | 7 | 9 |
| ckecol7i — Evaluating the massive underreporting and undertesting of COVID-19 cases in multiple global epicenters | 2 | 14 | 11 | 4 |
| w0sb4qnl — Covid-19: Lack of capacity led to halting of community testing in March, admits deputy chief medical officer. | unjudged | 9 | 3 | 11 |

The grade 2 paper hnbatlj0, “Evaluating the massive underreporting and undertesting of COVID-19 cases in multiple global epicenters,” moves from rank 11 in32M fusion to rank 1 in68M fusion. BM25 already ranks it1; 68M promotes it from neural rank 20 to 10, allowing the same fixed lexical contribution to lift it to fused rank 1. The unjudged care-home testing item17pav1bg remains neural rank 1 but is BM25 rank 47, so it drops from fused rank 1 to 3. This is a concrete example of combining lexical strength with a more favorable neural rank. Query nDCG rises0.5112 to 0.8048.

### Query 33: What vaccine candidates are being tested for Covid-19?

nDCG@10: 32M 0.9017; 32M fusion 1.0000; 68M 0.8510; 68M fusion 0.8339.

| Paper ID / title | Supplied relevance | 32M fusion rank | 68M rank | 68M fusion rank |
|---|---|---:|---:|---:|
| l9l6z1o0 — [At least 68 vaccine candidates under development]. | 2 | 1 | 1 | 1 |
| o8bkorjn — Vaccines for COVID-19: The current state of play | 2 | 4 | 2 | 2 |
| wxagjqbt — COVID-19 Vaccine Candidates: Prediction and Validation of 174 SARS-CoV-2 Epitopes | 2 | 2 | 24 | 13 |
| f5xs0tv2 — Immunogenicity of a DNA vaccine candidate for COVID-19 | 2 | 3 | 32 | 15 |
| zwf26o63 — Another Set of Coronavirus Vaccine Candidates | 1 | 20 | 4 | 3 |
| ievuxa6k — Vaccines for COVID-19: the current state of play | 2 | 5 | 3 | 4 |
| zwsvlnwe — A single-dose live-attenuated YF17D-vectored SARS-CoV2 vaccine candidate | 1 | 19 | 10 | 5 |
| ld0vo1rl — COVID-19 coronavirus vaccine design using reverse vaccinology and machine learning | 2 | 6 | 14 | 12 |

For vaccine candidates, the grade 2 paper wxagjqbt, “COVID-19 Vaccine Candidates: Prediction and Validation of 174 SARS-CoV-2 Epitopes,” falls from 32M fusion rank 2 to 68M fusion rank 13 (neural rank 3 to 24). Another grade 2 paper f5xs0tv2 falls from fused rank 3 to 15. Meanwhile the grade 1 item zwf26o63 rises from fused rank 20 to 3. The new model places some less strongly judged papers ahead of grade 2 papers, lowering query nDCG from 1.0000 to 0.8339. The first result stays relevant, so this loss does not change reciprocal rank.

## Verification and saved artifacts

Verified 20,000 saved rows, exact candidate membership, finite scores and deterministic rank order; original32M standalone/fusion IDs, order and scores reproduced exactly. Both model asset manifests reverified. All 697 protected existing files unchanged.68M maximum raw-score difference from its five-query pilot: 0; changed pilot ranking observations: 0.

Each version has its own rankings.tsv, measurements.json and evaluation.json. comparison.json contains aggregate quality, latency and paired uncertainty; examples.json has paper movements; verification.json and source_manifest.json provide reproducibility checks. Partial snapshots retain query-level progress.

Current Streamlit and defaults remain unchanged. Keep both experimental68M rankings saved regardless of whether the latency/quality tradeoff justifies a later app option.
