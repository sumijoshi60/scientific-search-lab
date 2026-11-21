# Fixed TREC-COVID transfer evaluation

The log-TF + stemming configuration selected on SciFact did **not** transfer as an
overall improvement here. All 50 packaged queries searched all 171,332 papers.

| Model | Stage | nDCG@10 | Recall@100 | MRR@10 | Mean ms |
| --- | --- | ---: | ---: | ---: | ---: |
| baseline | frozen | 0.3992 | 0.0804 | 0.5739 | 66.1 |
| improved | frozen | 0.3117 | 0.0614 | 0.5085 | 65.0 |

Improved-minus-original nDCG@10 was -0.0875, with paired-query
95% percentile interval [-0.1421, -0.0366].
There were 15 nDCG wins, 4 ties and 31 regressions.
The reciprocal-rank difference interval includes zero; do not claim that every
metric difference is established with equal certainty.

## Evaluation and uncertainty

Settings/model hashes were fixed before scores. We retained the packaged query
text only, supplied linear graded gains (2 vs 1), grade >=1 recall/MRR, log2 DCG
discount, top-10/top-100 cutoffs and equal-weight macro averaging over all 50
queries. Raw -1 sentinel rows were omitted from the nonnegative assessment map;
their papers retain their returned ranks and receive zero credit as unjudged.
Raw qrels were unchanged. Unjudged does not mean scientifically irrelevant.

The library was ir-measures with explicit pytrec_eval nDCG/Recall and MS MARCO
cutoff RR. Every query and mean agreed with independent arithmetic. Unique order
scores preserved saved ranks, including exact cosine ties.

Paired query bootstrap: 5,000 draws, seed 20261116. All 50 topics form **one**
connected component via shared judged relevant papers. A cluster-bootstrap
interval is therefore not estimable; none is reported. Ordinary query intervals
assume more independence than the topic structure may support. They are not a
guarantee of performance on new topics or a new dataset.

Recall@100 uses all supplied relevant papers as its denominator, without capping.
Every query has over 100 relevant papers. The macro mean theoretical ceiling is
0.2674; a value below 1 is unavoidable. Raw recall must not be compared to
SciFact as if corpus difficulty/ceilings were equal, or confused with capped recall.

Both models returned 5,000 saved ranking rows, reproduced all 50 rankings after
reloading, and preserved original index hashes. Timings use an identical nonfinal
warmup and one measured transform/scoring/top-100/record-assembly pass per query.
Loading, evaluation, saving and replay are excluded. Models ran sequentially to
limit memory; machine/order effects and a single pass limit speed conclusions.
Per-query timings, total worker/evaluation runtimes and peak RSS are saved.

## Three weak fixed-improved results

1. Query 1, origin of COVID-19: all ten improved top results are unjudged. Generic
   titles such as “What is COVID-19?” outrank the supplied grade-1 origin paper
   dv9m19yk, which drops from rank 3 to 14. Missing labels reduce measured credit;
   they do not prove those returned papers are useless.
2. Query 2, weather: nDCG falls from 0.6417 to 0. The improved top results include
   metaphorical “weathering the storm” titles; Snowball maps weather/weathering to
   the same stem. The first judged relevant result is rank 15. Baseline ranks two
   grade-2 weather papers first. This is an observed lexical failure; both weighting
   and stemming changed in the main comparison, so it does not isolate one cause.
3. Query 3, immunity/cross protection: the improved model's first relevant result
   is rank 11 (grade 2, es908m37). It contributes to Recall@100 but is outside the
   top-10 cutoffs, so RR@10 and nDCG@10 are zero. Eight top-10 results are unjudged.

The complete records, labels and comparisons are in `../examples.json`. These
post-hoc examples are not an unbiased sample. Later experiments are separate in
`../exploratory/REPORT.md`; they do not replace this frozen transfer result.
