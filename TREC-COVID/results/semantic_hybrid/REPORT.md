# Semantic and hybrid retrieval: one exploratory comparison

Frozen CPU static-retrieval-mrl-en-v1 checkpoint, full1024 dimensions, normalized float32 embeddings, entire title+abstract without truncation. Static learned token embeddings provide semantic similarity but lack contextual word-order modeling. Exact full-corpus scan; no ANN or corpus fine-tuning. Hybrid is equal-weight RRF(k=60) over top1000 plain BM25 and top1000 semantic results.

| Method | nDCG@10 | Recall@100 | MRR@10 | Mean retrieval ms |
|---|---:|---:|---:|---:|
| bm25_control | 0.575544 | 0.093714 | 0.758000 | 628.4 |
| BM25 + feedback (historical) | 0.608306 | 0.109291 | 0.765389 | 2734.6 |
| semantic | 0.445440 | 0.071857 | 0.611556 | 202.8 |
| hybrid | 0.625495 | 0.099606 | 0.864000 | 832.0 |

## Paired differences

- semantic minus bm25_control, nDCG@10: -0.130104, query-bootstrap95% [-0.2171804029010486, -0.0459749920699557]; 16 wins/2 ties/32 regressions.
- semantic minus bm25_control, Recall@100: -0.021857, query-bootstrap95% [-0.03494108832223821, -0.009009268507340799]; 15 wins/1 ties/34 regressions.
- semantic minus bm25_control, MRR@10: -0.146444, query-bootstrap95% [-0.26566666666666666, -0.027330555555555584]; 10 wins/21 ties/19 regressions.
- semantic minus bm25_feedback, nDCG@10: -0.162866, query-bootstrap95% [-0.25307326319004037, -0.07383045577200256]; 14 wins/2 ties/34 regressions.
- semantic minus bm25_feedback, Recall@100: -0.037434, query-bootstrap95% [-0.05234530854272004, -0.02321380086025453]; 12 wins/1 ties/37 regressions.
- semantic minus bm25_feedback, MRR@10: -0.153833, query-bootstrap95% [-0.27700138888888887, -0.03160138888888903]; 9 wins/21 ties/20 regressions.
- hybrid minus bm25_control, nDCG@10: +0.049951, query-bootstrap95% [0.004342751758743714, 0.09543039486849385]; 30 wins/3 ties/17 regressions.
- hybrid minus bm25_control, Recall@100: +0.005891, query-bootstrap95% [-0.0013368803224127822, 0.012945450944544848]; 27 wins/3 ties/20 regressions.
- hybrid minus bm25_control, MRR@10: +0.106000, query-bootstrap95% [0.023325000000000005, 0.19233333333333336]; 12 wins/32 ties/6 regressions.
- hybrid minus bm25_feedback, nDCG@10: +0.017189, query-bootstrap95% [-0.030172669101859447, 0.06579403399281887]; 25 wins/4 ties/21 regressions.
- hybrid minus bm25_feedback, Recall@100: -0.009686, query-bootstrap95% [-0.01858901296129245, -0.0011709725699780207]; 19 wins/1 ties/30 regressions.
- hybrid minus bm25_feedback, MRR@10: +0.098611, query-bootstrap95% [0.016995833333333335, 0.1815041666666666]; 12 wins/34 ties/4 regressions.

## Examples

Query 23: what kinds of complications related to COVID-19 are associated with hypertension?

- bm25_control: nDCG@10 0.718827; first judged-relevant rank 1.
- semantic: nDCG@10 0.855348; first judged-relevant rank 1.
- hybrid: nDCG@10 0.858793; first judged-relevant rank 1.

Query 42: Does Vitamin D impact COVID-19 prevention and treatment?

- bm25_control: nDCG@10 0.881356; first judged-relevant rank 1.
- semantic: nDCG@10 0.614587; first judged-relevant rank 1.
- hybrid: nDCG@10 0.889403; first judged-relevant rank 1.

Query 48: what are the benefits and risks of re-opening schools in the midst of the COVID-19 pandemic?

- bm25_control: nDCG@10 0.881730; first judged-relevant rank 1.
- semantic: nDCG@10 0.000000; first judged-relevant rank 15.
- hybrid: nDCG@10 0.598395; first judged-relevant rank 1.

Query 46: what evidence is there for dexamethasone as a treatment for COVID-19?

- bm25_control: nDCG@10 0.221011; first judged-relevant rank 5.
- semantic: nDCG@10 0.876907; first judged-relevant rank 1.
- hybrid: nDCG@10 0.615689; first judged-relevant rank 1.

## Limits

Same50 previously examined queries and supplied qrels: this is exploratory, not a new final test. No parameter sweep or local tuning/training. Pretrained data overlap cannot be ruled out. The static model card lists public retrieval and biomedical training data. Its semantic capabilities are limited compared with a contextual transformer; these findings do not characterize all semantic models. Unjudged papers are not known irrelevant; pooling bias can penalize newly retrieved papers.

5000 paired-query bootstrap draws,seed20261116, unadjusted for repeated experiments. All queries form one shared-paper connected group; meaningful cluster-bootstrap sensitivity unavailable.

Semantic timing includes query encoding and exact top1000 search. Hybrid latency sums both retrieval components and fusion measured in sequential stages, excluding loading/build/save/evaluation. BM25 with feedback uses historical latency, not a fresh same-session speed comparison. Index build statistics are in data/index/semantic_static_retrieval/index_config.json.

The E5 pilots were resource-only and produced no quality scores; they motivated the CPU-friendly static model selection. All original models, reports, UI/defaults, SciFact and Country Search remain protected. Source/model/environment/index hashes record the experiment.

Use the separate CLI: SciFact/.venv/bin/python TREC-COVID/search_semantic.py --method hybrid --query "hypertension complications covid" --top-k 10. Use --method semantic for the dense-only version. The two environments must be retained.
