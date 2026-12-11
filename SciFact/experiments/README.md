# SciFact experiment index

SciFact has **5,183 corpus records**. Its development/final queries and supplied
judgments are separate from the later TREC-COVID work.

| Stage | Code / records | Evidence and status |
|---|---|---|
| Query-overlap audit and split | [Dataset guide](../README.md), [draft split](../results/draft_split/) | Related queries were set aside;190 set-aside train queries remain excluded |
| Full-corpus TF-IDF baseline | [build_tfidf.py](../build_tfidf.py), [evaluate.py](../evaluate.py) | Original sparse TF-IDF/cosine implementation preserved |
| TF-IDF/BM25 experiments | [run_experiments.py](../run_experiments.py) | [Development report](../results/experiments/REPORT.md); log TF + stemming selected for original comparison |
| Held-out original/improved comparison | [final_evaluation.py](../final_evaluation.py) | [Final report](../results/final_test/REPORT.md):300 official test queries; nDCG@10 .5775→.6592, Recall@100 .8836→.9166, MRR@10 .5438→.6177 |
| Feedback, hybrid and TinyBERT | [Extension results](../results/optional_extensions_dev/), [streamlit_extensions.py](../streamlit_extensions.py) |619 development queries; these later extensions did not get a new untouched final test |
| Interactive comparison | [app_improved.py](../app_improved.py), original [app.py](../app.py) | Baseline and later versions remain selectable; [run instructions](../README.md) |

This index preserves original implementation/result paths. Downloaded data,
models and environments are not included in Git; see [setup](../../docs/setup.md).
