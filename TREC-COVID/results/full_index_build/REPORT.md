# Full TREC-COVID indexes built and verified

Both fixed TF-IDF configurations have been fitted on all **171,332 papers** and
saved separately. The build used local CPU and separate sequential processes.
The 50 test queries and relevance judgments were not loaded for fitting, and no
relevance evaluation was run. Only the same fixed technical probes established
during the sample check were used to validate saved indexes.

## Measured results

| Measurement | Original baseline | Log TF + stemming |
| --- | ---: | ---: |
| Paper rows | 171,332 | 171,332 |
| Vocabulary features | 214,752 | 174,618 |
| Nonzero matrix entries | 16,251,994 | 15,442,333 |
| Fitting + initial validation | 17.60 seconds | 648.03 seconds (10.80 minutes) |
| Sparse matrix arrays | 186.64 MiB | 177.38 MiB |
| Saved model | 379.97 MiB | 369.65 MiB |
| Peak process RSS during build/verification | 1.13 GiB | 1.10 GiB |

The two worker runs and final preservation checks took about **11 minutes
25 seconds** in total. Matrix array sizes exclude vocabulary, paper text and
Python/runtime objects. Saved model sizes include those model/record components.
Peak RSS is the worker high-water mark, including loading, fitting, saving and
verification; it is not steady-state search memory or matrix storage alone.

The sample-based resource estimate was sufficient for this build. Both workers
stayed below the sampled 3 GiB peak-RSS guard. The longest step was English
Snowball stemming during improved fitting. These are measured build costs, not
evidence about relative search quality.

## What stayed fixed

- Original baseline: lowercase word features, raw TF, smoothed corpus IDF, L2
  normalization and sparse cosine scoring.
- Improved: the same settings with logarithmic TF and the existing English
  Snowball stemming function.
- Title + newline + supplied text are the document input; no stopword removal,
  title boosting, feature cap or vocabulary-frequency cutoff was added.
- Settings and source hashes were frozen in `plan.json` before the build.
- Vocabulary, IDF and paper vectors were fitted afresh from TREC-COVID papers;
  no SciFact-fitted vectors or relevance judgments were reused as training data.
- The existing shared SciFact settings, stemming and ranking code were imported;
  the TREC-COVID wrapper handles empty documents without changing the scoring rule.

## Validation

Three targeted pipeline tests passed before execution. Each full build then:

1. Checked the verified corpus SHA-256 and exact 171,332-record count.
2. Validated unique string paper IDs, matrix row/record alignment, sparse shape,
   finite positive stored values, unit norms for nonempty rows and zero norms for
   empty rows.
3. Retained the entirely empty paper `ivoyalxq` as the only zero vector in each
   index. It is excluded naturally from positive-score results.
4. Checked title-only paper `kw2ii44r` against its complete title, obtaining
   self-cosine approximately 1. This is a vector/ID sanity check, not relevance
   evaluation.
5. Checked blank and entirely unknown queries return no results, and technical
   probe results obey positive-score sorting and exact-tie ID-string order.
6. Re-transformed 73 bounded records, including missing-title cases, the empty
   record, title-only probe and longest text, agreeing with saved paper rows to
   1e-12.
7. Saved and released the fitted model, reloaded it, and verified exact matrix
   and IDF-array hashes, full ID order and identical technical-probe records/scores.
8. Published the index directory only after checks passed, using a staging
   directory and rename. No existing index was overwritten.

Final auditing verified artifact hashes, vocabulary sizes and unique ID lists for
both indexes, unchanged raw corpus and source-code hashes, and all 163 protected
project-file hashes (the original protection set plus frozen SciFact artifacts).
SciFact and Country Search were not modified.

The technical probe timings in each `technical_checks.json` are not a latency
benchmark over the 50 final queries. They must not be presented as test-set latency
or evidence of relevance improvement.

## Saved files

Each folder `data/index/baseline/` and `data/index/improved/` contains:

- `model.joblib`: fitted vectorizer, full CSR paper matrix, original IDs and records.
- `document_ids.json`: original IDs in matrix row order.
- `vocabulary.json`: term/stem to zero-based feature-column mapping.
- `build_config.json`: settings, source/code/version hashes, dimensions, sizes,
  measured runtime/memory and artifact checksums.
- `technical_checks.json`: save/reload and technical-probe checks.

Paths above are relative to the TREC-COVID project root. The implementation is
`build_full_indexes.py`; it refuses to overwrite an existing recorded build or
index directory. The loaded model requires `tfidf_pipeline.py` and its shared
SciFact source dependencies to remain available.

This results folder contains the frozen plan, final summary, progress records and
an independent artifact/preservation verification. No all-query/document dense
matrix was constructed.

## Next step

Discuss and freeze the evaluation adapter before running both saved indexes on
all 50 packaged test queries. Keep the previously recorded metric settings and
grade >= 1 relevance threshold. Handle the two raw -1 rows as documented unjudged
sentinels, retaining raw files unchanged and omitting those entries from the
nonnegative assessment map. Evaluate the two fixed models without further tuning,
then report per-query/aggregate metrics, comparable latency, paired uncertainty
and limitations. This evaluation has not been run.

ENG-26 / 15.1: full index preparation is complete. The issue's retrieval,
evaluation and resource-report deliverables are not all complete yet.
