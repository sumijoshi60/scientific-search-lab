# TREC-COVID pipeline and resource check

Both fixed TF-IDF configurations passed technical checks on 2,000- and
10,000-paper samples. The full 171,332-paper index has **not** been built. No
TREC-COVID query texts or relevance judgments were used for sampling, fitting or
the technical search probes. No relevance evaluation or parameter selection was
performed.

## What we did

Selected papers deterministically by SHA-256 of a fixed seed plus paper ID,
independently of query text, relevance labels and corpus file order. Each sample
also includes three deliberate edge cases: the actual empty record, a record
missing its title and the longest combined title/text record. Each sample retains
its exact declared size and stores papers in original corpus order.

These forced records mean the samples are not purely random. They are suitable
for exercising the pipeline and making rough resource estimates, not measuring
retrieval quality. `plan.json` records the selection rule, seed, IDs, sample
hashes and source-code hashes before sample execution.

Built each fixed configuration in a fresh, separate Python process. All four
workers ran sequentially, so only one sample model was actively processed at a
time. A sample-only guard rejects sizes other than 2,000 and 10,000.

The new `tfidf_pipeline.py` reuses the original settings and exact Snowball
tokenizer from SciFact, with an explicit adaptation for zero paper vectors. No
tokenizer, weighting or vocabulary-cutoff improvements were selected here.
The wrapper also reproduces SciFact's original experiment wrapper exactly on a
nonempty fixture: vocabulary, matrix values and returned search records agree for
both configurations.

## Measurements

| Sample | Configuration | Build seconds | Vocabulary | Sparse array MiB | Peak process MiB |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2,000 | Original baseline | 0.240 | 23,440 | 2.20 | 204.8 |
| 2,000 | Log TF + stemming | 8.564 | 17,618 | 2.09 | 205.7 |
| 10,000 | Original baseline | 1.011 | 50,287 | 10.82 | 308.5 |
| 10,000 | Log TF + stemming | 42.532 | 38,118 | 10.28 | 250.5 |

Build time includes preprocessing, fitting and validation of the sparse matrix.
Peak process memory is the worker's measured RSS high-water mark, including
imports, sample text, model construction, save/reload and verification. It is not
just matrix storage. The imported runtime alone measured approximately 175 MiB.
Matrix array bytes count data/indices/row pointers, excluding the vocabulary,
stored records, runtime and other Python objects.

The 10,000-paper serialized artifacts were 24,101,654 bytes for baseline and
23,233,574 bytes for improved. Four technical query probes exercised normal
matching, title-only matching, blank input and unknown vocabulary; their timings
are stored in individual summaries and are not a statistical latency benchmark.

## Handling the data correctly

- All sampled papers keep their original IDs and matrix rows, including missing
  title/text records.
- The entirely empty paper `ivoyalxq` remains present with a zero vector. It never
  appears in positive-score results. All other sampled rows have unit norm.
- Title-only papers remain searchable. For example, actual paper `kw2ii44r` has
  an empty text field. Searching its complete title produces self-cosine
  approximately 1 in both models. This is a vector/ID check, not a relevance claim.
- Re-transforming bounded paper records agrees with the corresponding fitted
  matrix rows within 1e-12.
- Blank and entirely unknown queries return no results.
- Positive scores, exact-tie ID order and result-to-record mappings are valid.
- Saved/reloaded models retain exact IDs, matrix array hashes, scores and records.
- Three unit tests passed, covering missing fields/zero rows, corrupt or duplicate
  IDs, and serialization/tie behavior.
- All 161 protected files remain unchanged. SciFact's frozen final-test inputs
  and saved models also retain their original hashes.

The two -1 qrel sentinel rows identified during data inspection are unaffected;
qrels were not inputs to this resource check. Their documented handling remains
part of the later evaluation preparation.

## What this suggests for the full build

The machine is an M1 Mac with 8 GB RAM. Immediately before the check,
`memory_pressure -Q` reported 48% system-wide memory free; the workspace volume
had about 35 GiB available storage. These are snapshots and can change.

Scaling measured build time by the corpus/sample text-character ratio gives:

| Configuration | Approximate central build estimate | Rough planning range |
| --- | --- | --- |
| Baseline | 17–20 seconds | 9–40 seconds |
| Improved | 11.7–12.2 minutes | 5.9–24.3 minutes |

These estimates exclude downloading and additional full-run serialization and
evaluation. The planning ranges simply apply 0.5x–2x to the observed scaled
estimates; they are not confidence intervals. Stemming is the main additional
preprocessing cost in the improved sample. Vocabulary growth, long documents,
paging and other applications can cause nonlinear changes.

Scaling the largest sample's sparse arrays by paper count suggests approximately
185 MiB for baseline and 176 MiB for improved. An intentionally simple process
projection (import footprint + document-scaled extra peak) gives approximately
2.38 GiB baseline and 1.41 GiB improved. These are estimates, not measured full
requirements or firm bounds; different vocabulary growth and Python overhead may
change them. The earlier 1–3 GB disk working budget remains reasonable as a
planning allowance, with actual artifact sizes to be measured.

**Recommendation:** proceed to a measured full build with one model at a time,
saving and releasing each model before the next. Monitor process memory while
building. If actual resource pressure makes the run infeasible, stop and report
the measured blocker; do not silently reduce the corpus or alter fixed settings.

The user requested an explanation before that build, so this step stops here.

## Artifacts

- `plan.json`: deterministic selection and pre-run provenance.
- `sample_2000.jsonl`, `sample_10000.jsonl`: exact sampled paper records.
- `{baseline,improved}_{2000,10000}/`: sample-only models and measurement summaries.
- `summary.json`: complete measurements and explicit extrapolation formulas/results.
- `verification.json`: configuration equivalence and preservation checks.

From the workspace root:

```sh
SciFact/.venv/bin/python -m unittest discover -s TREC-COVID -p 'test_*.py' -v
```

`check_resources.py` intentionally refuses to overwrite the existing measurements.
It is a sample-check runner, not the full-index entry point.
