# Findings: semantic and hybrid retrieval

Implemented separate semantic retrieval and plain-BM25 + semantic rank fusion over all 171,332 TREC-COVID records, evaluated on the same 50 queries and supplied relevance judgments. No existing default or app was replaced.

| Method | nDCG@10 | Recall@100 | MRR@10 |
|---|---:|---:|---:|
| Original BM25 | 0.575544 | 0.093714 | 0.758000 |
| BM25 + Rocchio-style feedback | 0.608306 | 0.109291 | 0.765389 |
| Static semantic retrieval | 0.445440 | 0.071857 | 0.611556 |
| BM25 + semantic RRF hybrid | 0.625495 | 0.099606 | 0.864000 |

Hybrid has the highest observed nDCG and MRR among these methods. BM25 with feedback has higher recall. Semantic search alone is weaker than BM25 on this experiment, but contributes complementary rankings that help the combined method. This result is specific to the selected static model and fixed fusion setup, not all semantic search.

Hybrid versus BM25: nDCG mean difference +0.049951, paired-query bootstrap 95% interval [0.004343,0.095430]; 30 queries improve, 3 tie and 17 regress. Hybrid versus BM25 with feedback: +0.017189, interval [-0.030173,0.065794]; 25 improve,4 tie,21 regress. The latter interval includes zero, so it does not establish a reliable nDCG advantage over feedback. Hybrid finds a judged-relevant paper at rank1 for40 queries, compared with31 for BM25 and33 for feedback. Recall@100 is lower than feedback by0.009686, with interval[-0.018589,-0.001171].

All these intervals reuse previously examined queries and are exploratory/unadjusted. The queries form one shared-paper connected group, so meaningful cluster-bootstrap sensitivity is unavailable. Pretrained model data exposure cannot be ruled out. Do not treat this as a new held-out final confirmation.

## Model and method

The CPU-oriented sentence-transformers/static-retrieval-mrl-en-v1 checkpoint averages learned token embeddings; it does not use a contextual transformer at inference. It can represent semantic associations, but lacks contextual word-order modeling. The official model card lists public retrieval and biomedical training data. Full1024-dimensional float32 vectors, L2 normalization, complete title + newline + abstract, no truncation or local fitting. A pinned model revision and file checksums are recorded in the model manifest. Its official model card is https://huggingface.co/sentence-transformers/static-retrieval-mrl-en-v1.

The E5-small-v2 resource-only pilot estimated90-165minutes for full-corpus encoding, prompting the resource-based switch before any quality scoring. The final static model built the complete index in190.8seconds with1.90GiB peak process RSS. The matrix is about669.3MiB. One completely empty record retains its ID/row as a zero vector and is excluded from retrieval. All nonempty vectors have unit norm; a64-record sample reproduced after re-encoding.

Exact full-corpus cosine search supplies1000 semantic candidates. Plain BM25 supplies1000 candidates independently. Hybrid adds 1/(60+rank) per component, uses zero contribution for a missing component, resolves exact ties by original paper-ID string and returns100 results for evaluation. No Rocchio feedback is used in the hybrid. Settings were fixed before scoring; there was no parameter sweep or judgment-based fusion.

## Actual examples

For query46 (dexamethasone treatment evidence), nDCG rises from0.2210 with BM25 to0.6157 with hybrid; standalone semantic gets0.8769. The first judged-relevant result moves from rank5 to1. This also illustrates a limitation of fusion: semantic-only hits can be outranked by papers appearing in both lists.

For query48 (school reopening benefits/risks), hybrid regresses from BM25's0.8817 to0.5984; semantic gets0.0000 at10, with its first judged-relevant result at15. Fusion can also import weak semantic results. The example file includes paper titles, IDs, grades and each candidate-list rank.

For the previously discussed hypertension query23, hybrid nDCG is0.8588 versus BM25's0.7188, while feedback remains stronger on that query at0.9669. For vitamin-D query42, hybrid is0.8894 versus BM25's0.8814 and feedback's0.6759. No one method wins every query.

Unjudged top-ten papers average4.24 for semantic,1.12 for BM25 and1.44 for hybrid. Unjudged does not mean known irrelevant; incomplete assessment pools can affect comparisons. These observations do not prove that unknown papers are relevant.

## Timing, validation and use

Fresh mean retrieval: semantic202.8ms, BM25 top1000 628.4ms, hybrid stage-summed832.0ms. Feedback's2734.6ms is an unchanged historical measurement. Hybrid totals sum sequential component searches plus fusion, excluding model/index loading, embedding build, saving and evaluation; they are not interleaved controlled timing or CLI wall-clock latency. Indexes load in separate stages to limit memory.

Two targeted arithmetic tests passed. All50 semantic rankings reproduced after model reload; all50 hybrid rankings reproduced from saved candidate files; fresh BM25 top100 reproduced its historical run. Library metrics agree with independent arithmetic. The hybrid live-query CLI matched saved query46 top10, a novel semantic query produced results, and blank input returned no results. All274 protected prior files, frozen source hashes, model files and dense index hashes were reverified. Existing SciFact, Country Search and TREC-COVID Streamlit files were unchanged.

Separate CLI, from the workspace root:

```sh
SciFact/.venv/bin/python TREC-COVID/search_semantic.py --method semantic --query "indoor ventilation and airborne coronavirus transmission" --top-k 10
SciFact/.venv/bin/python TREC-COVID/search_semantic.py --method hybrid --query "what evidence is there for dexamethasone as a treatment for COVID-19?" --top-k 10
```

Keep both environments. The semantic environment is isolated at TREC-COVID/.venv-semantic; requirements-semantic-lock.txt records its exact packages. Protocol, source/model/index hashes, full candidate rankings, top100 runs, per-query metrics, paired intervals and examples are retained beside this report. Completed experiments refuse to overwrite existing results. The index builder can resume a matching partial checkpoint.
