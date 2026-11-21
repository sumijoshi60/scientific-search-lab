# SciFact TF-IDF development evaluation

Completed 2026-11-14. This evaluates the fixed saved baseline, not an improved model.

## Results in plain language

| Measurement | Result | Meaning |
| --- | ---: | --- |
| Mean nDCG@10 (primary) | 0.5981 | Ranking credit in the first ten, relative to an ideal ordering |
| Mean Recall@100 | 0.9117 | Average fraction of supplied relevant papers retrieved within 100 |
| MRR@10 | 0.5549 | Average reciprocal rank of the first supplied relevant paper within ten |
| Original mean search latency | 4.95 ms | Saved in-process search time, not evaluation runtime |
| Original median / p95 search latency | 5.04 / 5.48 ms | From the same original search pass |

These are scores, not probabilities of a correct answer. The system retrieves papers;
it does not decide whether a scientific claim is true. A relevant paper may contradict
the query. Recall is macro averaged per query, not pooled across all judgments.

Of 619 development queries:

- 278 have a supplied relevant paper at rank 1.
- 481 have at least one within the first 10.
- Another 88 have their first supplied relevant paper at ranks 11-100.
- 50 have no supplied relevant paper in the saved first 100.

Thus broad retrieval is stronger than first-page placement. High Recall@100 does
not mean every user sees a relevant result immediately. The main next learning
discussion is why these failures occur, before authorizing any improvement.

## What was evaluated

The saved 61,900 results (100 per development query) from
`results/runs/scifact_tfidf_baseline_dev/rankings.tsv` were evaluated against the
698 supplied train-judgment rows belonging to the 619 working development queries.
Every judgment grade in this subset is 1. The full corpus contains 5,183 papers.

The 300 official final queries and 190 set-aside queries were excluded. The fitted
TF-IDF index, query split, original rankings and saved latency measurements were
not changed. Only three selected development queries were re-scored diagnostically
with the same configuration to locate expected papers beyond the saved top 100.
This did not change the evaluation input rankings or introduce a new configuration.

## Calculation conventions

Established library: `ir-measures==0.4.3`, using `pytrec-eval-terrier==0.5.11` for
nDCG and recall, and ir-measures' MS MARCO provider for cutoff reciprocal rank.
Exact measures are recorded in `evaluation_config.json`.

- Binary relevance: supplied grade >= 1 for Recall and RR.
- nDCG: linear gain equal to the supplied grade, divided by log2(rank + 1).
  The ideal denominator sorts all supplied grades and takes the first ten.
- Unjudged returned papers remain in their original positions and receive zero
  credit. They are not labeled confirmed irrelevant, and are not removed to make
  a condensed ranking. SciFact here has positive-only supplied rows, no explicit
  zero-grade rows, so most returned papers lack a judgment for that query.
- RR@10 is calculated for each query; its unweighted mean is MRR@10. No relevant
  paper within ten gives RR@10 = 0. A relevant paper at 11 does not contribute.
- All 619 queries are included in the arithmetic means, including zeros. None
  lack positive supplied judgments; that situation would trigger an explicit error.
- The library consumes scores rather than stored rank fields. Unique evaluator
  order scores (100, 99, ..., 1) preserve the exact saved ordering. This prevents
  a provider's score-tie policy from silently changing a saved cosine tie. These
  numbers are only an order adapter, not new retrieval scores or relevance labels.

Definitions and provider behavior were checked against the primary documentation:
[measures](https://ir-measur.es/en/latest/measures.html),
[Python interface](https://ir-measur.es/en/latest/getting-started.html).

## Worked example and verification

For supplied relevant papers A, B and C, put A at rank 2 and B at rank 4, and leave
C outside the first 100. Other returned papers are unjudged.

- Recall@100 = 2/3 = 0.6666667.
- RR@10 = 1/2 = 0.5.
- DCG@10 = 1/log2(3) + 1/log2(5) = 1.0616063.
- Ideal DCG@10 = 1 + 1/log2(3) + 1/log2(4) = 2.1309298.
- nDCG@10 = 1.0616063/2.1309298 = 0.4981893.

The library matches all these values. `worked_example.json` preserves both sets of
numbers. Independent direct arithmetic also agrees with every reported per-query
score and with all three macro averages to 1e-12.

Four evaluation tests cover the example, an empty result, relevant papers at ranks
11, 100 and 101, linear graded gains, macro averaging with zeros, and preservation
of positions occupied by unjudged/explicit-zero papers. All 15 project tests passed.
Input validation checks all query/paper IDs, uniqueness, rank order, score validity,
top-100 completeness, split membership and original input/output hashes.

## Three weak results

| Query | What happened | Main observation |
| --- | --- | --- |
| 173: Bcp1 chaperones Rpl23 | Expected paper 8126244 at diagnostic rank 1303; all three metrics 0 | Both specific entity tokens are absent from the fitted vocabulary; expected title/abstract does not mention chaperone either |
| 955: OCT3/4 and chromatin remodeling | Expected papers at 79 and 162; Recall@100 0.5, top-10 metrics 0 | OCT3/4 becomes oct3 + 4, while the expected papers use Oct4; exact wording dominates the first result |
| 4: colorectal-cancer diagnosis | Expected paper 22942787 at rank 13; Recall@100 1, top-10 metrics 0 | The first paper repeats metastases; the supplied expected abstract lacks that word |

These are illustrative cases selected after evaluating development queries, not
an unbiased sample or a count of how often each mechanism occurs. The original
claim wording is preserved even if awkward or scientifically doubtful.

`WEAK_RESULTS.md` contains the queries, expected titles and abstracts, returned
titles, explanations and qualified possible follow-ups. `weak_results.json` adds
full returned abstracts, IDs, ranks, and word-by-word contributions to the cosine
scores. The full-rank diagnostic reproduces each saved top-100 ordering and scores
within 1e-12. Unjudged returned papers are not treated as proven false positives.

## Latency and limitations

Latency comes from the original ranking run: query transformation, token
diagnostics, sparse dot product, sorting and result assembly. It excludes engine
loading, output serialization and writes. It was measured sequentially on the
recorded local machine with no explicit warmup. Evaluation runtime is not reported
as search latency, and these measurements are not deployment performance promises.

The 619-query development subset is custom: 190 official train queries were set
aside based on related/uncertain links to final queries. The overlap audit can miss
paraphrases, and retained development queries may contain related versions within
that group. These results are not directly interchangeable with evaluations on all
809 official train queries or the official 300-query test set.

Supplied judgments are incomplete and positive-only in this subset. A paper absent
from the answer sheet may still be useful. Title/abstract-only retrieval can also
miss claim-specific information present elsewhere in a paper. This benchmark does
not establish scientific correctness, real-world usefulness or transfer to TREC-COVID.

No improvement experiments, parameter tuning, final evaluation or TREC-COVID run
were performed. No independent human technical review is claimed.

## Reproduce and milestone comments

From the SciFact folder:

```sh
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m unittest discover -s . -p 'test_*.py' -v
.venv/bin/python evaluate.py
.venv/bin/python inspect_weak_results.py
```

Run the last two commands together: the diagnostic report fingerprints the aggregate
report, whose execution timestamp changes if evaluation is rerun. Original saved
rankings are reused, not overwritten. Inputs, code, package versions and relevant
output hashes are recorded in the configuration and aggregate files.

ENG-19 / 13.1 calculation implementation and automated checks are complete. The
original task's independent technical-review check remains for the end, as the user
requested; no reviewer approval is implied. Suggested comment:

> Implemented nDCG@10, Recall@100 and RR@10/MRR@10 with ir-measures. Recorded linear
> nDCG gains, relevance threshold >=1, unjudged handling and saved-order preservation.
> The hand-worked example and independent arithmetic match all 619 queries and
> aggregate scores. All 15 tests pass. Code and worked example are saved; independent
> technical review is deferred until the end.

ENG-20 / 13.2 deliverables are complete. Suggested comment:

> Evaluated the fixed SciFact TF-IDF baseline on 619 development queries: nDCG@10
> 0.5981, Recall@100 0.9117, MRR@10 0.5549. Saved per-query metrics, averages, original
> search latency and configuration. Investigated three weak queries with expected
> and returned papers and token-level evidence. Documented incomplete judgments,
> abstract-only coverage and custom-split limitations. Final queries remain reserved;
> no improvement experiments have started.
