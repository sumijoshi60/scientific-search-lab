"""Explain the single saved Rocchio experiment; no fitting or new ranking runs."""
import csv
import json

import numpy as np

from evaluation_support import ROOT, read_inputs, write_json, write_tsv


def main():
    out=ROOT/"results/rocchio"
    result=json.loads((out/"comparison.json").read_text())
    queries,judgments,_=read_inputs()
    texts={q["_id"]:q["text"] for q in queries}
    traces={t["query_id"]:t for t in map(json.loads,(out/"feedback_traces.jsonl").read_text().splitlines())}
    folders={"original":out/"baseline_control","rocchio":out/"rocchio","bm25":ROOT/"results/exploratory/bm25"}
    metrics,rankings={},{}
    for name,folder in folders.items():
        with (folder/"per_query.tsv").open() as f:metrics[name]={r["query_id"]:r for r in csv.DictReader(f,delimiter="\t")}
        rankings[name]={qid:[] for qid in texts}
        with (folder/"rankings.tsv").open() as f:
            for row in csv.DictReader(f,delimiter="\t"):rankings[name][row["query_id"]].append(row)
    order=sorted(texts,key=lambda q:(float(metrics["rocchio"][q]["nDCG@10"])-float(metrics["original"][q]["nDCG@10"]),-int(q)),reverse=True)
    selected=list(dict.fromkeys(order[:2]+order[-2:]+["48"]))
    wanted=set()
    for q in selected:
        wanted.update(t["document_id"] for t in traces[q]["feedback_documents"])
        for name in folders:
            wanted.update(r["document_id"] for r in rankings[name][q][:5])
            first=next((r for r in rankings[name][q] if judgments[q].get(r["document_id"],0)>=1),None)
            if first:wanted.add(first["document_id"])
    papers={}
    with (ROOT/"data/raw/corpus.jsonl").open() as stream:
        for line in stream:
            paper=json.loads(line)
            if paper["_id"] in wanted:papers[paper["_id"]]=paper
    cases=[]
    for q in selected:
        def describe(doc,rank,score):
            return dict(document_id=doc,rank=int(rank),score=float(score),title=papers[doc]["title"],
                        text=papers[doc]["text"],supplied_grade=judgments[q].get(doc),
                        judgment_status="judged" if doc in judgments[q] else "unjudged")
        feedback=[describe(d["document_id"],d["rank"],d["first_pass_cosine"]) for d in traces[q]["feedback_documents"]]
        models={}
        for name in folders:
            first=next((r for r in rankings[name][q] if judgments[q].get(r["document_id"],0)>=1),None)
            models[name]=dict(metrics={k:float(metrics[name][q][k]) for k in ["nDCG@10","Recall@100","RR@10"]},
                 top5=[describe(r["document_id"],r["rank"],r["score"]) for r in rankings[name][q][:5]],
                 first_relevant=describe(first["document_id"],first["rank"],first["score"]) if first else None)
        cases.append(dict(query_id=q,query=texts[q],feedback_documents=feedback,added_terms=traces[q]["added_terms"],
                          models=models,selection="Post-hoc illustrative best two gains/worst two losses plus known school query; not a representative sample"))
    write_json(out/"examples.json",cases)
    summaries=result["models"]
    rows=[dict(name="Original TF-IDF (fresh control)",**summaries["baseline_control"]["metrics"],mean_latency_ms=summaries["baseline_control"]["latency_ms"]["mean"],stage="fresh paired run"),
          dict(name="Original TF-IDF + Rocchio",**summaries["rocchio"]["metrics"],mean_latency_ms=summaries["rocchio"]["latency_ms"]["mean"],stage="fresh paired run; exploratory"),
          dict(name="BM25",**result["bm25_historical"]["metrics"],mean_latency_ms=result["bm25_historical"]["latency_ms"]["mean"],stage="historical exploratory reference; latency not remeasured")]
    write_tsv(out/"leaderboard.tsv",rows)
    delta=result["comparisons"]["baseline_control"]["nDCG@10"]
    recall=result["comparisons"]["baseline_control"]["Recall@100"]
    rr=result["comparisons"]["baseline_control"]["MRR@10"]
    doc=f"""# Rocchio on original TF-IDF: one exploratory TREC-COVID experiment

## Result

This fixed Rocchio setup did **not** establish a ranking improvement. It slightly
reduced observed nDCG@10, lowered MRR@10, and produced a very small recall increase.
It also roughly doubled same-run mean retrieval latency. Keep the earlier models
and conclusions; no default or saved baseline was replaced.

| Method | nDCG@10 | Recall@100 | MRR@10 |
| --- | ---: | ---: | ---: |
| Original TF-IDF, fresh control | {rows[0]['nDCG@10']:.4f} | {rows[0]['Recall@100']:.4f} | {rows[0]['MRR@10']:.4f} |
| Original TF-IDF + Rocchio | {rows[1]['nDCG@10']:.4f} | {rows[1]['Recall@100']:.4f} | {rows[1]['MRR@10']:.4f} |
| BM25, unchanged historical reference | {rows[2]['nDCG@10']:.4f} | {rows[2]['Recall@100']:.4f} | {rows[2]['MRR@10']:.4f} |

Rocchio nDCG improved on {delta['wins']} queries, tied on {delta['ties']} and
regressed on {delta['regressions']}. Its first relevant result was at rank 1 for
{summaries['rocchio']['relevant_first']} queries versus {summaries['baseline_control']['relevant_first']} originally.
It had {summaries['rocchio']['no_relevant_top10']} queries without a listed relevant
top-10 result versus {summaries['baseline_control']['no_relevant_top10']} originally.

## Exactly what was implemented

Positive-only Rocchio pseudo-relevance feedback over the unchanged original
full-corpus TF-IDF matrix (171,332 rows, 214,752 columns):

1. Transform the original packaged query text with the saved baseline vectorizer.
2. Retrieve the top 5 positive-cosine papers; tie by original paper-ID string.
3. Average their normalized sparse document vectors using sparse multiplication.
4. Retain all original query features plus the top 20 positive new centroid
   features. New-term ties use the feature string. No extra stopword or term-length
   filter is introduced in this first experiment.
5. Compute q' = 1.0 × q + 0.5 × retained feedback, then L2 normalize.
6. Search the same full matrix again and save up to 100 positive results.

Gamma is zero: there is no negative feedback. Original query terms also receive
their feedback weight, rather than adding only new terms. Blank/unknown queries
return no results; missing feedback or beta=0 falls back to the original vector.
All settings/source hashes were frozen before the run in `protocol.json`.
There was one declared configuration and no parameter sweep or per-query rescue.

Rocchio does not fit a new corpus index. Its separate `model_spec.json` references
the checksum-verified original index and records settings/code hashes; it avoids
making a redundant 380 MiB copy of the same paper matrix. CLI:

```sh
SciFact/.venv/bin/python TREC-COVID/rocchio.py --query "school reopening" --top-k 5
```

The output includes result records, the first-pass feedback IDs and exact added
terms/weights. Streamlit was not changed by this experiment.

## Confidence intervals and interpretation

These are Rocchio-minus-original paired-query 95% percentile intervals:

| Metric | Mean difference | Interval |
| --- | ---: | --- |
| nDCG@10 | {delta['mean_delta']:+.4f} | [{delta['query_paired_percentile_95'][0]:+.4f}, {delta['query_paired_percentile_95'][1]:+.4f}] |
| Recall@100 | {recall['mean_delta']:+.4f} | [{recall['query_paired_percentile_95'][0]:+.4f}, {recall['query_paired_percentile_95'][1]:+.4f}] |
| MRR@10 | {rr['mean_delta']:+.4f} | [{rr['query_paired_percentile_95'][0]:+.4f}, {rr['query_paired_percentile_95'][1]:+.4f}] |

The nDCG/recall intervals include zero, so they do not clearly establish an
improvement or decline. MRR's interval is negative under the query-bootstrap
assumptions. Bootstrap uses 5,000 draws and seed 20261116, matching our earlier
convention. All 50 queries form one connected shared-relevant-paper group, so no
meaningful cluster interval is available. Ordinary query intervals may understate
dependence. This is exploratory reuse of already-inspected queries, not fresh
independent confirmation; intervals are unadjusted for the broader model search.
Uncapped recall and its below-1 ceiling remain unchanged. Unjudged results retain
their positions and get zero credit, without being called truly irrelevant.

## Concrete successes and failures

- **Query 43, violence during the pandemic:** added terms include family, women,
  restrictions and increased. nDCG rises from 0.8502 to 1.0000. This shows how
  feedback can emphasize useful vocabulary when the first results are useful.
  The whole query was reweighted too, so no single added term is proven causal.
- **Query 33, vaccine candidates:** feedback begins with generic "What is
  COVID-19?" records. Added terms include is, role, important, treatments, our and
  pandemic. The first listed relevant result moves from rank 7 to 31, and nDCG
  drops from 0.2727 to 0. This is a concrete query-drift failure.
- **Query 48, school reopening:** added features include moral, distress,
  emotional, facilities and training. Its first listed relevant result drops
  from rank 11 to 36. nDCG is zero both times, so that deterioration would be
  hidden if only the top-10 aggregate were inspected.
- **Query 2, weather:** nDCG rises from 0.6417 to 0.8057, although its feedback
  also adds noisy words. The exact top terms and all result labels are preserved;
  do not assume every added feature is a useful synonym.

These post-hoc illustrations are not a representative causal study. `examples.json`
contains actual query text, all selected expansion weights, feedback titles and
supplied labels (joined only after retrieval), top results and first relevant
positions for original/Rocchio/BM25. `feedback_traces.jsonl` covers every query.

The recurring limitation is the top-result assumption. Unjudged or generic
first-pass titles can supply high-weight features, so Rocchio can reinforce the
wrong topic. This experiment deliberately adds no extra common-word filter;
that is a possible future controlled change, not a fix applied after seeing
these scores. This result does not establish that every Rocchio configuration
fails. It establishes that this declared configuration is not a supported
replacement for our original or strongest observed BM25 method.

## Runtime, checks and preservation

Same-session mean retrieval: original {rows[0]['mean_latency_ms']:.1f} ms,
Rocchio {rows[1]['mean_latency_ms']:.1f} ms
({rows[1]['mean_latency_ms']/rows[0]['mean_latency_ms']:.2f}×). Mean Rocchio components:
first pass {result['mean_stage_ms']['first_pass_seconds']:.1f} ms, feedback/term
construction {result['mean_stage_ms']['feedback_seconds']:.1f} ms, second pass
and assembly {result['mean_stage_ms']['second_pass_seconds']:.1f} ms.

Method order alternated by query; both had identical synthetic warmups and shared
the same loaded immutable model. Rocchio timing includes trace bookkeeping.
Loading, writes, metric calculation and reproducibility replay are excluded.
Historical BM25 timing ({rows[2]['mean_latency_ms']:.1f} ms) is contextual only:
it was not remeasured in this controlled session. Peak process RSS was
{result['peak_RSS_bytes']/2**20:.1f} MiB, with no new dense corpus matrix or fitting.

Four targeted tests passed, including the hand-calculated four-paper example,
new-term limits, deterministic ties, empty/unknown queries, beta=0 identity,
input validation and no document-matrix mutation. Both methods saved 5,000 rows.
Fresh baseline IDs/scores and metrics reproduce the historical original run.
Every Rocchio feedback set, added-term list and ranking reproduces after a fresh
model load. Library scores/means match direct arithmetic. Assessment labels were
parsed only after retrieval, trace saving and replay. The two -1 rows remain
unjudged and raw qrels are unchanged. All {result['protected_files_unchanged']}
protected artifact hashes remained unchanged; matrix hashes also verify no
in-memory mutation. SciFact, Country Search, original indexes, earlier reports
and existing apps remain preserved.

## Files and reproduction

- `protocol.json`, `model_spec.json`: fixed settings, source/index checksums.
- `baseline_control/`, `rocchio/`: rankings, per-query metrics, summaries.
- `paired_vs_*.tsv`, `comparison.json`: paired deltas and uncertainty.
- `feedback_traces.jsonl`, `examples.json`: exact feedback/expansion evidence.

From the workspace root:

```sh
cd TREC-COVID
../SciFact/.venv/bin/python -m unittest test_rocchio -v
```

`run_rocchio.py` refuses to overwrite recorded output. A fresh reproduction must
use a separate working copy, preserve the original baseline and reference runs,
then run that entry point once. No automatic tuning, deployment, model selection
from a new held-out set or external messages were performed.
"""
    (out/"REPORT.md").write_text(doc)
    print(json.dumps(dict(examples=selected,leaderboard=rows,ndcg_difference=delta),indent=2))


if __name__=="__main__":main()
