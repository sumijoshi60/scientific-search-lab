# Scientific Search Lab

A scientific-paper search project built through measured experiments on
**SciFact** and **TREC-COVID**. The current application searches titles and
abstracts from **171,332 TREC-COVID records** through a custom HTML frontend.

![Scientific Search desktop interface](docs/images/scientific-search-desktop.jpg)

## Current application

**BM25 → 100 unique publications → MiniLM → Haiku reranking the top 20**

PostgreSQL supplies the papers and index-building source. The evaluated local
BM25 index retrieves candidates, duplicate publications are removed before
reranking, MiniLM scores 100 papers, and Haiku uses the clearer relevance prompt
to reorder 20. Models are pretrained; this project does not fine-tune them.

The interface has one fixed algorithm, expandable abstracts, source-record links,
**Show 5 more papers**, and Useful / Not useful feedback. Feedback is recorded;
it does not automatically train the model or change rankings. Successful results
are cached, with explicit cache and fallback labels. API credentials remain on
the server. This is a **local portfolio demo**, not an internet deployment.

With the existing local environments, database and artifacts prepared:

```sh
# Run from the repository root.
SciFact/.venv/bin/python TREC-COVID/postgres_pilot.py --start
SciFact/.venv/bin/python TREC-COVID/web/server.py
```

Open [Scientific Search](http://127.0.0.1:8512/).
**A fresh clone is not enough to run the app:** downloaded corpora, model
checkpoints, indexes, publication maps and credentials are deliberately excluded.
See [setup and local assets](docs/setup.md) and the [web app guide](TREC-COVID/web/README.md).

## Recorded evaluation

The current early unique-publication pipeline was evaluated on all **50 original
BEIR TREC-COVID queries**, using the unchanged supplied document-ID judgments:

| nDCG@10 | Recall@100 | MRR@10 | Mean latency | P95 latency |
|---:|---:|---:|---:|---:|
| 0.8523 | 0.1136 | 1.0000 | 5.896 s | 7.943 s |

These are recorded **warm, uncached backend** measurements, excluding startup
and browser rendering. The run's usage-priced API estimate was **$0.0560 for 50
queries**; it is historical, not a quote for future provider pricing. See the
[full comparison](TREC-COVID/results/publication_dedup_v1/official50_eval_v1/final/REPORT.md).

The original 50 topics were reused for model selection, so these are exploratory
results, **not an independent final test**. Removing aliases affects the official
document-ID scores: an unjudged retained ID receives no credit even if a judged
alias exists. The [publication-level analysis](TREC-COVID/results/publication_dedup_v1/official50_publication_v1/final/REPORT.md)
keeps conflicting grades unresolved. A separate 50-question follow-up used
incomplete AI judgments; its bounds are not confidence intervals or human-validated
blind-test scores. See [evaluation conventions](docs/experiment-history.md#reading-the-results).

SciFact's earlier held-out comparison improved nDCG@10 from **0.5775 to 0.6592**
on 300 official test queries. Its later neural extensions were compared on
619 development queries; those extensions did not get a new untouched final test.
See the [SciFact final report](SciFact/results/final_test/REPORT.md).

## Explore the project

| Area | Start here |
|---|---|
| Current custom application | [Web app](TREC-COVID/web/README.md) |
| All experiment families and decisions | [Experiment history](docs/experiment-history.md) |
| TREC-COVID experiment scripts and reports | [Experiment index](TREC-COVID/experiments/README.md) |
| SciFact baselines and extensions | [SciFact experiment index](SciFact/experiments/README.md) |
| Preserved Streamlit comparison interface | [TREC-COVID research interface](TREC-COVID/README.md#preserved-research-interface) |
| Earlier country-search project | [Country Search](Country%20Search/PROJECT_PLAN.md) |
| What belongs in Git and where code lives | [Repository guide](docs/repository-guide.md) |
| Earlier progress presentation | [Saved PowerPoint](progress-presentation/output/Scientific_Search_Progress.pptx) |

Runtime modules retain their evaluated paths because the current app and research
versions share code and artifact signatures. The experiment indexes organize
entry points and evidence without duplicating or relocating that shared code.
Historical results remain under each dataset's `results/` directory. Downloaded
assets, API payloads, local interface snapshots and unrelated private files stay
on disk, outside Git. Nothing was deleted to publish this repository.

## Verification

```sh
SciFact/.venv/bin/python -m unittest discover -s TREC-COVID/web -p test_web.py -v
node --check TREC-COVID/web/public/app.js
```

The web checks use a fake engine, temporary feedback database and saved rankings;
they make no paid requests. They cover fixed settings, all 50 saved official
rankings, cache/fallback presentation, session isolation and HTTP boundaries.
Additional dataset and experiment tests are documented alongside their code.
See the [publication verification record](docs/publication-check.md) for the
scope of the repository cleanup and checks.

Relevance means a paper addresses a question; it does not establish that a
scientific claim is true. Dataset, paper, model, font and icon materials retain
their respective source terms and attribution.
