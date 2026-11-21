# Scientific search improvement experiments

Completed 2026-11-14. All results below use only the 619 working development queries
and the full 5,183-paper SciFact corpus. The original app and baseline are preserved.

## Main finding

The strongest development candidate is **TF-IDF with logarithmic term frequency
and English Snowball stemming**. Compared with the original baseline:

| Measurement | Original | Candidate |
| --- | ---: | ---: |
| nDCG@10 | 0.5981 | **0.6850** |
| Recall@100 | 0.9117 | **0.9323** |
| MRR@10 | 0.5549 | **0.6480** |
| Queries with listed relevant paper first | 278 | **344** |
| Queries without a listed relevant paper in the first 10 | 138 | **100** |
| Queries without a listed relevant paper in the first 100 | 50 | **40** |

This is an absolute nDCG gain of 0.0869, or about 14.5% relative to baseline, **not
14.5 percentage points of accuracy**. It improved nDCG for 190 queries, tied for
378, and regressed for 51. It is a development-selected candidate, not a proven
held-out improvement. No final or set-aside query was evaluated.

## Why the cosine numbers were low

No normalization defect was found: every baseline paper vector has unit L2 length,
and a stored paper compared with itself has cosine 1. Cosine measures vector
alignment, not a percentage of correctness or relevance probability. The query is
short; the abstract has many additional weighted words. Matching a few important
words can therefore yield useful results with cosine well below 0.5.

For the actual example `diffusion imaging newborn brain`:

- The query has 4 nonzero word features; paper 4983 has 135.
- All 4 query words occur in that paper, but account for only about 14.85% of the
  paper's squared vector weight. Other words consume the rest of its unit length.
- Cosine is 0.2647. Even perfect query weighting restricted to those same four
  coordinates could reach at most sqrt(0.1485), approximately 0.3853, for this fixed
  document vector. A universal 0.5 threshold is incompatible with that geometry.

Across the original 619 top results, the median cosine is 0.3432. There are **213
queries with a supplied relevant paper first even though its cosine is below 0.5**.
For query 116, a listed relevant paper is first at 0.1842; for query 1158, one is first
at about 0.1100 (see raw rankings for the latter). Conversely, some scores above
0.7 occur for papers without a supplied judgment; absence of a judgment does not
prove those papers irrelevant.

The decisive experiment: logarithmic TF raises nDCG from 0.5981 to 0.6519 while
**lowering** average top cosine from 0.3589 to 0.2807. The strongest combined model
also has a lower average top cosine (0.3245) than baseline. Higher raw numbers are
therefore not the optimization target. No score multiplication, rescaling or fake
percentage conversion was applied.

`cosine_diagnosis.json` records the actual words, score contributions and geometry.

## Every configuration, including weak results

All single changes were declared in `plan.json` before execution. After those
results, `followup_plan.json` declared exactly two combinations. No parameter sweep
or per-query rescue rules were added.

| Configuration | nDCG@10 | Recall@100 | MRR@10 | Mean search ms |
| --- | ---: | ---: | ---: | ---: |
| Baseline control | 0.5981 | 0.9117 | 0.5549 | 4.00 |
| Logarithmic TF | 0.6519 | 0.9157 | 0.6132 | 4.00 |
| Word unigrams + bigrams | 0.6039 | 0.9004 | 0.5610 | 6.85 |
| Character n-grams (3-5, within words) | 0.6060 | 0.9309 | 0.5621 | 28.60 |
| Snowball stemming | 0.6090 | 0.9297 | 0.5645 | 4.33 |
| Title TF multiplied by 3 | 0.5995 | 0.9039 | 0.5613 | 4.12 |
| Stop-word removal, preserving negation | 0.5994 | 0.9079 | 0.5557 | 2.50 |
| BM25Okapi | 0.6617 | 0.9116 | 0.6295 | 15.06 |
| Log TF + stemming | **0.6850** | **0.9323** | **0.6480** | 4.35 |
| Log TF + word bigrams | 0.6263 | 0.9028 | 0.5879 | 6.95 |

Interpretation:

- **Log TF helped:** it reduces the dominance of repeatedly mentioned words. This
  was the largest TF-IDF single-change gain, with 149 wins and 54 regressions.
- **BM25 helped top-ten quality:** 168 wins, 67 regressions. Broad recall was nearly
  unchanged and this simple Python implementation was slower. BM25 scores are on
  a different, unbounded scale; an average top score of 43.87 is not comparable
  with a cosine or a probability.
- **Stemming helped more in combination:** it connects word forms such as interacts
  and interactions. Alone it gave a small mean nDCG gain with 83 wins and 90 losses;
  alongside log TF it produced the strongest result. It does not solve arbitrary
  aliases or recover words absent from the searchable text.
- **Character n-grams improved broad recall**, but produced only a small nDCG gain,
  132 wins versus 130 regressions, and much higher cost. The serialized model was
  about 75.6 MB compared with about 9.2 MB for the control; these file sizes are not
  total resident memory. Not recommended as the default from this evidence.
- **Word bigrams were not compelling:** slightly higher nDCG, lower recall, larger
  index and slower search. Combining them with log TF was worse than log TF alone.
- **Title boosting did little overall** and reduced recall. It was not worth adding
  at the tested weight. IDF was deliberately fitted on original text; only document
  title TF was boosted, avoiding a second confounded IDF change.
- **Stop-word removal mainly improved speed**, not ranking quality. One query
  returned only 22 positive-score papers; no zero-score fillers were invented.
  Negation and numeric tokens were retained by policy.

The model files and complete 619-query results, including failures, are retained
for every configuration. `leaderboard.tsv` also reports wins, ties, regressions,
bootstrap intervals, fitting time, sizes and raw-score type.

## Examples of improvements and regressions

These are post-hoc illustrative examples, not a representative sample. Expected
means listed in the supplied qrels; other returned papers remain unjudged.

### BM25: three queries where methods differ (ENG-22)

1. **Query 375**, circulating mitochondrial DNA and mortality: expected paper
   1522647 moves from **27 to 1**. The old first result repeatedly discusses
   mitochondrial processes in yeast; the new first result directly addresses ICU
   mortality. BM25's saturation and length normalization plausibly reduce repetition
   advantage, although this is not a component-by-component causal ablation.
2. **Query 364**, EGR2 and myelination: expected paper 1550937 moves from **1 to 13**.
   The new first result discusses myelination but is unjudged for this query; the
   expected abstract focuses on Egr2/Egr3 lymphocyte function. This is a benchmark
   regression, not evidence that the new first paper is useless.
3. **Query 4**, colorectal-cancer diagnosis: expected paper 22942787 moves from
   **13 to 10**. The first result stays the same, but the expected paper crosses the
   top-ten boundary. Recall@100 stays 1; RR@10 rises from 0 to 0.1.

### Strongest candidate: gains and remaining problems

- **Query 126**, HTLV infection in the UK: expected paper 24512064 moves from
  **36 to 1**. Stemming creates matches for `infect` and `peopl` in the expected
  source, while log TF dampens repetition. This is a concrete useful improvement.
- **Query 211**, COPI and viral replication: expected paper 13794374 falls from
  **1 to 14**. Its `copi` cosine contribution drops from about 0.422 to 0.146;
  broader viral/replication matches now outrank it. Dampening repeated identifiers
  can hurt. The supplied expected abstract is about lipid homeostasis, again showing
  how abstract coverage and judgments limit interpretation.
- **Query 955**, OCT3/4 interactions: expected papers improve from outside 100 and
  79 to **69 and 42**. Recall@100 rises from 0.5 to 1, but top-ten metrics remain 0.
  Stemming connects interact forms, but still does not equate OCT3/4 with Oct4.
- **Query 173**, Bcp1/Rpl23: the strongest model still finds none of the supplied
  relevant papers in 100. The specific names are absent from the baseline title/
  abstract vocabulary. The tested changes do not recover information that is missing.
- The earlier query 4 is worse with the combined candidate than baseline (expected
  paper 13 to 28), despite the overall gains. No claim of universal improvement.

Full queries, expected/returned titles and abstracts, ranks and per-query metrics
are in `comparison_examples.json`. The analyses there preserve these qualifications.

## Uncertainty, timing and reproducibility

All configurations use identical corpus, query IDs, top-100 policy, metrics and
unjudged handling. Gains are linear supplied grades for nDCG; binary threshold is
>=1 for recall/RR. Evaluation uses the same established providers and independent
arithmetic checks as the original baseline. No labels enter model fitting or scoring.

Paired bootstrap comparisons use 5,000 draws with seed 20261114. For the strongest
candidate's nDCG difference, the query-resampled 95% interval is approximately
**[+0.0679, +0.1060]**. A second interval resamples **379 clusters** formed by queries
sharing supplied relevant papers and is **[+0.0626, +0.1124]**. This acknowledges some
query dependence but cannot capture every related claim. Intervals are exploratory:
they are not corrected for testing multiple configurations or selecting a winner
using the same development queries. Final confirmation still needs reserved data.

The timings in the table are new measurements from a common harness, not compared
directly with the old 4.95-ms measurement. All include query processing, scoring,
top-result selection and title/abstract assembly, exclude fit/load/evaluation/writes,
and follow one fixed warmup. Timing variation, different feature costs and this
specific implementation matter; these are not deployment benchmarks. Stemming
takes about 28 seconds to fit this corpus versus about 0.67 seconds for baseline.

No all-query/all-document dense matrix is used. TF-IDF matrices remain sparse;
BM25 allocates only one document-score vector per query. Sparse array and serialized
model sizes are recorded; total peak process memory was not measured.

Every model was saved, independently reloaded, and checked on all 619 queries:
document order reproduced exactly and scores matched to 1e-12. The fresh baseline
control also reproduced the protected original run. All **19 tests passed**, and
`pip check` found no broken dependencies. Checksums confirm **161 protected files**
unchanged, including the app, baseline matrix, original rankings/evaluation, split
and Country Search. An audit record is in `protected_files.json`.

## How to try and reproduce safely

The normal Streamlit app still uses the original baseline. No automatic promotion
or final evaluation was performed. The candidate is ready to try separately:

```sh
# From the SciFact folder:
.venv/bin/python -m pip install -r requirements-experiments-lock.txt
.venv/bin/python experiment_search.py --name tfidf_log_stemming --query "diffusion imaging newborn brain" --top-k 5
```

To reproduce all experiments and diagnostics:

```sh
.venv/bin/python run_experiments.py
.venv/bin/python run_experiments.py --plan results/experiments/followup_plan.json
.venv/bin/python diagnose_cosine.py
.venv/bin/python summarize_experiments.py
.venv/bin/python -m unittest discover -s . -p 'test_*.py' -v
```

Rerunning replaces only isolated experiment outputs. It does not replace baseline
artifacts. `requirements-experiments.txt` lists optional additions; the lock file
pins the full experimental environment. Original requirements/lock files are kept.
To return to baseline, simply use the existing `app.py` or `search.py`; no rollback
of model files is needed. Use the baseline lock file in a fresh environment if an
exact baseline-only dependency environment is desired.

Source guidance: [rank-bm25](https://github.com/dorianbrown/rank_bm25) was selected as
a small existing BM25 implementation suitable for this local corpus, with fixed
defaults k1=1.5, b=0.75, epsilon=0.25 and shared baseline tokenization;
[scikit-learn text features](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction)
define TF-IDF, normalization and n-gram features;
[Snowball English](https://snowballstem.org/algorithms/english/stemmer.html) describes
the stemmer. No BM25 implementation was written from scratch.

## Milestones and recommendation

**ENG-22 / 14.1 is complete:** existing BM25 implementation chosen, same-data
comparison, saved settings/rankings/metrics/timing, three differing-query examples.
Suggested Linear comment:

> Compared rank-bm25 BM25Okapi with fixed TF-IDF on the same 5,183 papers and 619
> development queries. nDCG@10 increased from 0.5981 to 0.6617 and MRR@10 from 0.5549
> to 0.6295; Recall@100 was effectively unchanged. Saved models, rankings, per-query
> changes, common-harness timing and three wins/regressions examples. Final data
> remains reserved and the baseline app is unchanged.

**ENG-23 / 14.2 is complete:** word n-grams, character n-grams, stemming and title
boosting compared with fixed rules; unsuccessful results retained; combined settings
recorded separately. Suggested comment:

> Completed controlled lexical experiments plus two declared combinations. Log TF
> plus stemming was the strongest development candidate: nDCG@10 0.6850, Recall@100
> 0.9323, MRR@10 0.6480; 190 query wins and 51 regressions versus baseline. Saved
> leaderboard, per-query deltas, models, rankings, limitations and bootstrap intervals.
> Raw cosine scores were investigated and are not accuracy percentages. All 19
> tests pass; baseline/Country Search files are unchanged. No final evaluation run.

Recommend discussing this candidate and its regressions next, then fixing a final
comparison plan. ENG-24/final configuration approval and ENG-25/final testing are
not claimed complete. Further experiments or an app-default switch should be an
explicit next step, not silently mixed into this development result.
