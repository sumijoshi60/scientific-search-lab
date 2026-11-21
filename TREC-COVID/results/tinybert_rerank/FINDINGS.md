# Findings: TinyBERT reranks hybrid top100

This fixed TinyBERT configuration improved the observed top-result ranking over hybrid, BM25 and BM25 with Rocchio-style feedback on the same50 TREC-COVID queries. It introduces no new candidate papers: each query keeps exactly the100 IDs supplied by the saved full-corpus hybrid search.

| Method | nDCG@10 | Recall@100 | MRR@10 |
|---|---:|---:|---:|
| BM25 | 0.575544 | 0.093714 | 0.758000 |
| BM25 + Rocchio-style feedback | 0.608306 | 0.109291 | 0.765389 |
| Hybrid | 0.625495 | 0.099606 | 0.864000 |
| Hybrid top100 + TinyBERT | 0.684125 | 0.099606 | 0.956667 |

Compared with hybrid, nDCG improves on31 queries, ties on3 and regresses on16. The mean difference is+0.058630 (about9.4% relative); its exploratory paired-query bootstrap95% interval is[0.012251,0.105816]. Against BM25 with feedback, the difference is+0.075819, interval[0.017488,0.133165]. These are reused, previously inspected queries and unadjusted repeated experiments, not an independent final confirmation. Shared-paper dependence forms one connected group, so a meaningful cluster-bootstrap sensitivity estimate is unavailable.

The first judged-relevant result is at rank1 for46/50 queries, versus40/50 for hybrid,31/50 for BM25 and33/50 for BM25 with feedback. MRR@10 is not an accuracy percentage; this separate top1 count makes the improvement more concrete.

Recall@100 stays exactly identical to hybrid for every query because every candidate ID is conserved. Reranking changes order, not which papers are retrieved. BM25 with feedback retains higher Recall@100, so no method dominates every metric.

## What was implemented

Pinned cross-encoder/ms-marco-TinyBERT-L2-v2 checkpoint from the resource pilot, CPU/float32, batch16, one scalar relevance logit per query/paper pair. Input is query plus title/newline/abstract. Maximum512 paired tokens; the query remains intact and only paper text is truncated.255/5000 candidate inputs exceed that limit. Raw logits may be negative or zero: all candidates are retained. Sort descending logit, ties by original paper-ID string. No interpolation with hybrid scores, local training, model sweep or qrels during inference. The earlier resource pilot, existing models, app and defaults remain unchanged.

## Real improvement and failure examples

For dexamethasone-treatment evidence (query46), nDCG rises from0.615689 to0.788354. The grade2 paper 'The use of dexamethasone in the treatment of COVID-19' moves from hybrid22 to neural2. The grade0 'Multiple Myeloma in the Time of COVID-19' moves from3 to10. Its duplicate moves from4 to9, so neural scoring still leaves two grade0 papers in the top10. TinyBERT's first paper is another grade2 dexamethasone/oncology record, not a clinical evidence verdict.

For phylogenetic analysis (query37), nDCG rises from0.312677 to0.834563. A grade2 'Whole genome and phylogenetic analysis of two SARS-CoV-2 strains isolated in Italy...' record moves from33 to1; its duplicate moves from36 to2. The previous grade0 top-ranked sequencing paper moves from1 to13.

For testing/underreporting (query8), nDCG falls from0.920795 to0.441649. Two unjudged 'Lack of testing led to patients being discharged to care homes...' headlines move from hybrid22/21 to neural1/2. A grade2 underreporting/undertesting study moves from1 to4, and a grade2 testing-rates study moves from5 to31. The headlines are unjudged, not confirmed irrelevant. Their new positions reduce the judged relevance score and illustrate a plausible shift toward the 'lack of testing' phrasing; we have not isolated causal token contributions inside the neural model.

School reopening (query48) also regresses:0.598395 to0.465823, while BM25 and feedback scored0.881730 and0.933746. A strong aggregate result does not make the reranker best for every query.

## Cost, verification and use

Fresh incremental reranking averages416.1ms per100 candidates (median413.0ms,p95 535.5ms), including length accounting, tokenization, forward scoring, sorting and result assembly. Peak worker RSS is670.75MiB. Loading/imports, saving, reproducibility replay and evaluation are excluded. Adding historical hybrid retrieval gives an indicative1.248seconds per query; this is not a fresh end-to-end latency measurement. BM25 and feedback reference timings are historical as well.

Two targeted tests passed, specifically retaining negative logits and preserving candidate sets. All5000 ranked records reproduced after model reload, all50 candidate sets and per-query recall values match hybrid, and established-library metrics agree with independent arithmetic. Historical control metrics reproduce their saved values. The live CLI retrieves hybrid candidates afresh and matches the saved dexamethasone top10 after reranking; blank input is handled. All330 protected prior files, the experiment source hashes and model specification checksum were reverified. The separate existing benchmark audit passed27 artifacts.

Use the separate CLI from the workspace root:

```sh
SciFact/.venv/bin/python TREC-COVID/search_reranked.py --query "what evidence is there for dexamethasone as a treatment for COVID-19?" --top-k 10
```

Keep the two existing Python environments and the pinned checkpoint in resource_pilots/cross_encoder_tinybert/model. Model spec, protocol/source hashes, full rankings, per-query metrics, paired differences, input-truncation traces and illustrative examples are saved beside this report. Scores are relevance estimates, not probabilities or verification of scientific/clinical claims. The completed run refuses to overwrite existing outputs.
