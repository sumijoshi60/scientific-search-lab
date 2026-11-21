# Scientific Search Lab

A learning project for retrieving scientific papers and comparing search methods
using supplied relevance judgments. The project includes SciFact and TREC-COVID,
plus the earlier country-search project.

## What is implemented

- TF-IDF with cosine similarity and sparse matrices.
- BM25 and positive pseudo-relevance feedback using terms from initial results.
- Semantic retrieval with a pretrained static encoder.
- Hybrid retrieval using reciprocal rank fusion of BM25 and semantic rankings.
- TinyBERT reranking of hybrid's top 100 candidates.
- Streamlit interfaces, saved rankings, and evaluation using nDCG@10,
  Recall@100, MRR@10 and CPU query latency.

The original versions remain separate from the later experiments. Neural
retrieval and reranking reuse pretrained checkpoints without local fine-tuning.

## Project folders

| Folder | Contents |
| --- | --- |
| [SciFact](SciFact/README.md) | Search over 5,183 titles and abstracts, experiments, evaluation and Streamlit |
| [TREC-COVID](TREC-COVID/README.md) | Search over 171,332 papers, later retrieval extensions and evaluation |
| [Country Search](Country%20Search/PROJECT_PLAN.md) | Earlier country-search implementation |
| [reference](reference/) | Visual explanations of retrieval and evaluation concepts |
| [lessons](lessons/) | Learning aids |
| [progress-presentation](progress-presentation/output/Scientific_Search_Progress.pptx) | Presentation with examples, evaluation scores, latency and speaker notes |

## Results and interpretation

SciFact's latest extension comparison uses **619 development queries**. The
earlier original-versus-improved TF-IDF comparison also used a separate final
query set. The new feedback, hybrid and TinyBERT extensions have not been scored
on that final set.

TREC-COVID experiments reused the **same 50 topics**, so those comparisons are
exploratory rather than independent final-test results.

Saved results include:

- [SciFact extension comparison](SciFact/results/optional_extensions_dev/summary.json)
- [SciFact paired comparisons and uncertainty](SciFact/results/optional_extensions_dev/comparisons.json)
- [TREC-COVID later-method comparison](TREC-COVID/results/tinybert_rerank/comparison.json)

Latency records describe particular local CPU runs. They exclude loading unless
otherwise stated. TREC-COVID's TinyBERT pipeline latency adds timings measured
in separate stages. Streamlit searches that load models or start worker processes
can take longer. Absolute relevance scores and recall are not directly comparable
across the two datasets.

## Local setup and running the apps

See each project's README for its environments, data preparation, checkpoints,
index-building steps and saved experiment dependencies. **Cloning this repository
alone does not provide the datasets or executable model artifacts.**

The repository intentionally excludes virtual environments, downloaded corpora,
pretrained weights, serialized indexes, embeddings, database snapshots and large
intermediate candidate lists. Keep or restore those files locally before using
the corresponding app. Saved manifests record the original files and hashes;
paths in historical reports describe the machine where the experiments ran.
Some experiment scripts refuse to overwrite completed results, and some loaders
require exact saved artifacts. Reproducing an experiment may therefore require
a separate output location and its recorded artifacts. Summaries and rankings in
this repository document completed runs rather than claim that every experiment
can rerun from a fresh clone with one command.

With the required local assets already prepared, run from the repository root:

```sh
# SciFact
SciFact/.venv/bin/python -m streamlit run SciFact/app_improved.py \
  --server.address=127.0.0.1 --server.port=8502 --server.headless=true \
  --browser.gatherUsageStats=false

# TREC-COVID
SciFact/.venv/bin/python -m streamlit run TREC-COVID/app.py \
  --server.address=127.0.0.1 --server.port=8503 --server.headless=true \
  --browser.gatherUsageStats=false --server.fileWatcherType=none
```

Open SciFact at `http://127.0.0.1:8502` and TREC-COVID at
`http://127.0.0.1:8503`. Select a version and search the same query to compare.

Retrieval relevance does not establish whether a scientific claim is true.
Relevant evidence may support or contradict the query. Dataset and pretrained
model use remains subject to their respective source terms.
