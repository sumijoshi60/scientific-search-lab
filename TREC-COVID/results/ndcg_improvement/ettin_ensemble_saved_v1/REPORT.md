# Saved-ranking ensemble: 50% Ettin-68M / 25% Ettin-32M / 25% BM25

The fixed three-way combination did not improve our best observed result. Its nDCG@10 is 0.8309 versus 0.8336 for 75% Ettin-68M / 25% BM25; MRR@10 also falls. Keep the current best fusion. This experiment is saved for reference; no live version was built and Streamlit is unchanged.

## Method

Combined the raw standalone 68M and 32M rankings from the same saved full-50 evaluation with the original BM25 candidate ranks. All lists contain exactly the same 100 distinct papers for each of the 50 original topics. We did not combine the already-fused lists or average raw model logits.

For each paper, score = 0.50/(60 + 68M rank) + 0.25/(60 + 32M rank) + 0.25/(60 + BM25 rank). Sort by descending score, then document ID for exact ties. The old saved two-way fusion uses a common factor of two in its scores; that scale has no effect on order. Only this predeclared weight setting was evaluated, with no sweep or query-dependent choice.

Rankings were saved before relevance judgments were loaded. Evaluation uses the existing ir_measures providers and direct arithmetic checks: linear graded nDCG@10; Recall@100 and MRR@10 at relevance >=1; supplied grades 0/1/2; two -1 sentinels omitted. Unjudged papers remain in rankings with zero evaluation credit, which is not proof they are irrelevant.

## Results

| Version | nDCG@10 | Recall@100 | MRR@10 | Complete search latency |
|---|---:|---:|---:|---|
| Current best: 75% 68M / 25% BM25 | 0.8336 | 0.1230 | 0.9517 | 6.386 s mean, previously measured |
| New: 50% 68M / 25% 32M / 25% BM25 | 0.8309 | 0.1230 | 0.9450 | Not measured; saved ranks only |
| 75% 32M / 25% BM25 | 0.8180 | 0.1230 | 0.9500 | 2.422 s mean, previously measured |
| 68M alone | 0.8279 | 0.1230 | 0.9373 | 6.386 s mean, previously measured |

Against current best: mean nDCG difference **-0.0028** (about -0.33% relative); **15 wins / 18 ties / 17 regressions**. Exploratory paired-query 95% interval: [-0.0147, +0.0073]. It crosses zero, so the small observed decrease is not conclusive evidence of worse performance on new queries. There is no evidence here to justify replacing the current best. The 0.90 target was not reached.

Recall@100 is identical because fusion changes order within the same 100 papers. The ensemble remains above 32M fusion in observed average nDCG, but does not beat our stronger 68M fusion.

## Why combining models can help or hurt

Adding a model does not automatically correct mistakes. Compared with the previous best, we moved 25 percentage points of influence from 68M to 32M. Where 32M favors a useful paper that 68M ranks low, this can help. Where both models favor an unjudged item or 32M ranks an important paper lower, it can undo gains. The cases below illustrate the arithmetic and observed relevance; they are not claims about internal model reasoning.

### Query 33: What vaccine candidates are being tested for Covid-19?

nDCG@10: 0.8339 → 0.8835.

The grade-2 paper **wxagjqbt**, “COVID-19 Vaccine Candidates: Prediction and Validation of 174 SARS-CoV-2 Epitopes,” moves from fused rank **13 to 7**, entering the top 10. Its raw 32M rank is 3, compared with raw 68M rank 24 and BM25 rank 13. Giving 32M a vote recovers some of this paper's position. This is the type of improvement we hoped for.

| Paper ID | Relevance | Previous best rank | New rank | 68M input | 32M input | BM25 input |
|---|---|---:|---:|---:|---:|---:|
| l9l6z1o0 | 2 | 1 | 1 | 1 | 5 | 5 |
| o8bkorjn | 2 | 2 | 2 | 2 | 1 | 39 |
| ievuxa6k | 2 | 4 | 3 | 3 | 2 | 38 |
| zwf26o63 | 1 | 3 | 5 | 4 | 20 | 31 |
| p36zubnf | 2 | 6 | 4 | 5 | 7 | 32 |
| zwsvlnwe | 1 | 5 | 6 | 10 | 28 | 9 |
| wxagjqbt | 2 | 13 | 7 | 24 | 3 | 13 |
| 3sepefqa | 1 | 7 | 8 | 9 | 13 | 35 |

### Query 8: how has lack of testing availability led to underreporting of true incidence of Covid-19?

nDCG@10: 0.8048 → 0.6062.

The grade-2 paper **hnbatlj0**, “Evaluating the massive underreporting and undertesting of COVID-19 cases in multiple global epicenters,” falls from fused rank **1 to 4**. BM25 ranks it 1, but 32M ranks it 20 versus 68M rank 10, so transferring influence to 32M weakens it. Meanwhile the unjudged care-home testing paper **17pav1bg** moves from rank **3 to 1**: both neural models rank it 1 despite BM25 rank 47. The models reinforce a shared preference, reducing evaluation credit at the top. Unjudged does not mean proven irrelevant. This is the largest observed query regression (-0.1986 nDCG).

| Paper ID | Relevance | Previous best rank | New rank | 68M input | 32M input | BM25 input |
|---|---|---:|---:|---:|---:|---:|
| 17pav1bg | unjudged | 3 | 1 | 1 | 1 | 47 |
| hnbatlj0 | 2 | 1 | 4 | 10 | 20 | 1 |
| kusqyumn | 2 | 2 | 2 | 9 | 13 | 5 |
| 42efk4s5 | unjudged | 5 | 3 | 2 | 2 | 48 |
| ckecol7i | 2 | 4 | 6 | 11 | 21 | 2 |
| vq7k0gma | 2 | 6 | 5 | 12 | 12 | 6 |
| 79gozr1p | 2 | 9 | 7 | 7 | 6 | 30 |
| dz1lfwzp | 2 | 7 | 8 | 6 | 7 | 32 |

### Query 15: how long can the coronavirus live outside the body

nDCG@10: 0.2161 → 0.2863.

The judged-relevant paper **up5jpq45**, “Shell disorder analysis predicts greater resilience of the SARS-CoV-2 (COVID-19) outside the body and in body fluids,” moves from rank **3 to 1**. Its input ranks are 68M:11, 32M:3, BM25:1. The grade-0 outside-Wuhan clinical paper **ti9b1etu** moves from rank 1 to 2. The first relevant result therefore improves from rank 3 to rank 1. This is the largest observed query nDCG gain (+0.0703), though the query remains weak overall.

| Paper ID | Relevance | Previous best rank | New rank | 68M input | 32M input | BM25 input |
|---|---|---:|---:|---:|---:|---:|
| up5jpq45 | 1 | 3 | 1 | 11 | 3 | 1 |
| ti9b1etu | 0 | 1 | 2 | 5 | 10 | 11 |
| 65kw5eof | 0 | 2 | 4 | 7 | 12 | 8 |
| 75u57fw1 | 2 | 4 | 3 | 12 | 7 | 2 |
| 7reqkx3h | 0 | 7 | 5 | 4 | 2 | 41 |
| 4jg5sxyf | unjudged | 5 | 8 | 1 | 5 | 62 |
| wfnlp15o | 0 | 6 | 6 | 10 | 11 | 9 |
| jghzjqb6 | 0 | 8 | 7 | 2 | 1 | 67 |

## Latency and limitations

The saved-list fusion itself averaged **0.154 ms per query** on this run. This excludes model inference, retrieval, database lookup, file reads and browser rendering. It must not be compared with the current best's 6.386-second complete-search mean as if this were a faster search engine. No live ensemble latency was measured. A live version would require both models and would likely add inference time; the earlier rough 8–9-second expectation remains an unverified estimate.

All 50 topics have already been reused in earlier experiments. Results and 5,000-draw paired bootstrap intervals are exploratory and unadjusted for repeated comparisons. The shared-relevant-paper graph has only one connected cluster, so a cluster interval cannot be estimated. Examples were selected after evaluation only to explain outcomes.

## Verification and preservation

All 5,000 new score rows were checked against independent exact-fraction arithmetic; candidate identity and finite scores verified. Library metrics matched independent direct arithmetic for every query. Saved control metrics reproduced. All 199 protected existing source/results files remain unchanged. No model was loaded, no PostgreSQL requests made, no live version built, no app changes and no old outputs overwritten.

Files: rankings.tsv; evaluation.json (per-query scores); per_query_comparison.tsv; comparison.json (aggregates and intervals); examples.json (paper movements); fusion_timings.json; protocol.json; verification.json; source_manifest.json. Reproduce with `SciFact/.venv/bin/python TREC-COVID/compare_saved_ettin_ensemble.py` only in a fresh output directory: the script refuses to overwrite a completed experiment.
