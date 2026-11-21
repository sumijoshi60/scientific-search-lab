"""Assemble comparison reports/examples from saved rankings; never refit or tune."""
import csv
import json
import math
from collections import defaultdict

import numpy as np

from evaluation_support import ROOT, LABELS, clusters, paired, read_inputs, write_json, write_tsv


def table(rows):
    return "| Model | Stage | nDCG@10 | Recall@100 | MRR@10 | Mean ms |\n| --- | --- | ---: | ---: | ---: | ---: |\n"+"\n".join(
        f"| {r['name']} | {r['stage']} | {r['nDCG@10']:.4f} | {r['Recall@100']:.4f} | {r['MRR@10']:.4f} | {r['mean_latency_ms']:.1f} |" for r in rows)


def main():
    queries,judgments,_=read_inputs()
    names=["baseline","improved","log_only","bm25","stem_stopwords"]
    folders={n:ROOT/"results"/("evaluation" if n in names[:2] else "exploratory")/n for n in names}
    summaries={n:json.loads((p/"summary.json").read_text()) for n,p in folders.items()}
    metrics={}
    rankings={}
    for name,path in folders.items():
        with (path/"per_query.tsv").open() as f:metrics[name]={r["query_id"]:r for r in csv.DictReader(f,delimiter="\t")}
        rankings[name]=defaultdict(list)
        with (path/"rankings.tsv").open() as f:
            for row in csv.DictReader(f,delimiter="\t"):rankings[name][row["query_id"]].append(row)
    groups=clusters(queries,judgments)
    comparisons={}
    for name in names[2:]:
        comparisons[name]={}
        for ref in ("baseline","improved"):
            comparisons[name][ref]={label:paired([float(metrics[name][q["_id"]][key])-float(metrics[ref][q["_id"]][key]) for q in queries],groups) for label,key in LABELS.items()}
    write_json(ROOT/"results/exploratory/comparison_completed.json",dict(status="COMPLETE: all three declared variants",models={n:summaries[n] for n in names[2:]},comparisons=comparisons,
               historical_attempt="Original comparison.json/failure record retained; stop-word sparse representation repair documented separately",
               inference="Exploratory reused-query comparisons; no independent final confirmation; confidence intervals unadjusted for selection/multiple comparisons"))
    leader=[dict(name=n,stage="frozen" if n in names[:2] else "exploratory",**s["metrics"],mean_latency_ms=s["latency_ms"]["mean"],peak_RSS_MiB=s["peak_RSS_bytes"]/2**20,
                 model_MiB=s["serialized_model_bytes"]/2**20) for n,s in summaries.items()]
    leader.sort(key=lambda r:-r["nDCG@10"])
    write_tsv(ROOT/"results/leaderboard.tsv",leader)
    best=leader[0]["name"]
    weak=sorted(metrics["improved"],key=lambda q:(float(metrics["improved"][q]["nDCG@10"]),int(q)))[:3]
    win=max(metrics[best],key=lambda q:float(metrics[best][q]["nDCG@10"])-float(metrics["baseline"][q]["nDCG@10"]))
    loss=min(metrics[best],key=lambda q:float(metrics[best][q]["nDCG@10"])-float(metrics["baseline"][q]["nDCG@10"]))
    chosen=list(dict.fromkeys(weak+[win,loss]))
    wanted=set()
    for n in names:
        for q in chosen:
            wanted.update(r["document_id"] for r in rankings[n][q][:5])
            first=next((r for r in rankings[n][q] if judgments[q].get(r["document_id"],0)>=1),None)
            if first:wanted.add(first["document_id"])
    papers={}
    with (ROOT/"data/raw/corpus.jsonl").open() as f:
        for line in f:
            p=json.loads(line)
            if p["_id"] in wanted:papers[p["_id"]]=p
    querymap={q["_id"]:q["text"] for q in queries}
    cases=[]
    for q in chosen:
        models={}
        for n in names:
            def describe(row):
                d=row["document_id"]
                return dict(document_id=d,rank=int(row["rank"]),score=float(row["score"]),supplied_grade=judgments[q].get(d),
                            judgment_status="unjudged" if d not in judgments[q] else "judged",**{k:papers[d][k] for k in ("title","text")})
            first=next((r for r in rankings[n][q] if judgments[q].get(r["document_id"],0)>=1),None)
            models[n]=dict(metrics={k:float(metrics[n][q][k]) for k in ("nDCG@10","Recall@100","RR@10")},
                           first_relevant=describe(first) if first else None,top5=[describe(r) for r in rankings[n][q][:5]])
        cases.append(dict(query_id=q,query=querymap[q],purpose="One of three weakest fixed improved queries" if q in weak else "Post-hoc exploratory illustration",models=models))
    write_json(ROOT/"results/examples.json",dict(selection="Weakest fixed improved nDCG, numeric-ID tie break; plus largest best-exploratory gain/loss versus original. Illustrative, not representative.",cases=cases))
    main=json.loads((ROOT/"results/evaluation/comparison.json").read_text())
    ci=main["comparisons"]["improved"]["nDCG@10"]
    bci=comparisons[best]["baseline"]["nDCG@10"] if best in comparisons else None
    ceiling=float(np.mean([float(r["recall_at_100_ceiling"]) for r in metrics["baseline"].values()]))
    mean_unjudged={n:float(np.mean([int(r["unjudged_top10"]) for r in metrics[n].values()])) for n in names}
    fixedrows=[r for r in leader if r["stage"]=="frozen"]
    fixedtext=f"""# Fixed TREC-COVID transfer evaluation

The log-TF + stemming configuration selected on SciFact did **not** transfer as an
overall improvement here. All 50 packaged queries searched all 171,332 papers.

{table(fixedrows)}

Improved-minus-original nDCG@10 was {ci['mean_delta']:+.4f}, with paired-query
95% percentile interval [{ci['query_paired_percentile_95'][0]:+.4f}, {ci['query_paired_percentile_95'][1]:+.4f}].
There were {ci['wins']} nDCG wins, {ci['ties']} ties and {ci['regressions']} regressions.
The reciprocal-rank difference interval includes zero; do not claim that every
metric difference is established with equal certainty.

## Evaluation and uncertainty

Settings/model hashes were fixed before scores. We retained the packaged query
text only, supplied linear graded gains (2 vs 1), grade >=1 recall/MRR, log2 DCG
discount, top-10/top-100 cutoffs and equal-weight macro averaging over all 50
queries. Raw -1 sentinel rows were omitted from the nonnegative assessment map;
their papers retain their returned ranks and receive zero credit as unjudged.
Raw qrels were unchanged. Unjudged does not mean scientifically irrelevant.

The library was ir-measures with explicit pytrec_eval nDCG/Recall and MS MARCO
cutoff RR. Every query and mean agreed with independent arithmetic. Unique order
scores preserved saved ranks, including exact cosine ties.

Paired query bootstrap: 5,000 draws, seed 20261116. All 50 topics form **one**
connected component via shared judged relevant papers. A cluster-bootstrap
interval is therefore not estimable; none is reported. Ordinary query intervals
assume more independence than the topic structure may support. They are not a
guarantee of performance on new topics or a new dataset.

Recall@100 uses all supplied relevant papers as its denominator, without capping.
Every query has over 100 relevant papers. The macro mean theoretical ceiling is
{ceiling:.4f}; a value below 1 is unavoidable. Raw recall must not be compared to
SciFact as if corpus difficulty/ceilings were equal, or confused with capped recall.

Both models returned 5,000 saved ranking rows, reproduced all 50 rankings after
reloading, and preserved original index hashes. Timings use an identical nonfinal
warmup and one measured transform/scoring/top-100/record-assembly pass per query.
Loading, evaluation, saving and replay are excluded. Models ran sequentially to
limit memory; machine/order effects and a single pass limit speed conclusions.
Per-query timings, total worker/evaluation runtimes and peak RSS are saved.

## Three weak fixed-improved results

1. Query 1, origin of COVID-19: all ten improved top results are unjudged. Generic
   titles such as “What is COVID-19?” outrank the supplied grade-1 origin paper
   dv9m19yk, which drops from rank 3 to 14. Missing labels reduce measured credit;
   they do not prove those returned papers are useless.
2. Query 2, weather: nDCG falls from 0.6417 to 0. The improved top results include
   metaphorical “weathering the storm” titles; Snowball maps weather/weathering to
   the same stem. The first judged relevant result is rank 15. Baseline ranks two
   grade-2 weather papers first. This is an observed lexical failure; both weighting
   and stemming changed in the main comparison, so it does not isolate one cause.
3. Query 3, immunity/cross protection: the improved model's first relevant result
   is rank 11 (grade 2, es908m37). It contributes to Recall@100 but is outside the
   top-10 cutoffs, so RR@10 and nDCG@10 are zero. Eight top-10 results are unjudged.

The complete records, labels and comparisons are in `../examples.json`. These
post-hoc examples are not an unbiased sample. Later experiments are separate in
`../exploratory/REPORT.md`; they do not replace this frozen transfer result.
"""
    (ROOT/"results/evaluation/REPORT.md").write_text(fixedtext)
    extext=f"""# Exploratory TREC-COVID experiments

The user authorized exactly three additional configurations, declared in
`../../exploratory_plan.json` before viewing the frozen comparison scores.
These reuse the same 50 evaluation queries and are **exploratory**, not another
independent final test. No original model/result was replaced.

{table(leader)}

BM25 is the strongest observed configuration. Its nDCG gain over original TF-IDF
is {bci['mean_delta']:+.4f}, with unadjusted paired-query interval
[{bci['query_paired_percentile_95'][0]:+.4f}, {bci['query_paired_percentile_95'][1]:+.4f}].
It has {bci['wins']} wins, {bci['ties']} ties and {bci['regressions']} regressions versus
the original. Intervals after trying/selecting alternatives are unadjusted for
multiple comparisons and model selection. An independent dataset or held-out
topic set is needed to confirm a newly selected winner. Shared-paper cluster
uncertainty is not estimable because there is only one connected component.

## What helped and what did not

- **Log TF without stemming** did not beat either original or selected improved
  nDCG. Stemming alone cannot explain the main regression.
- **BM25**, k1=1.5, b=0.75, epsilon=0.25 and the original word tokenizer, achieved
  the strongest aggregate results. It also cost about
  {summaries['bm25']['latency_ms']['mean']/summaries['baseline']['latency_ms']['mean']:.1f}x
  original mean retrieval latency in this run. Its score scale is not cosine or
  probability. Peak worker RSS was {summaries['bm25']['peak_RSS_bytes']/2**30:.2f} GiB.
  Tokenization was streamed into the existing library without a duplicate
  corpus-wide token-list allocation; a toy equivalence test confirmed identical
  scores to list input.
- **Removing common word stems while retaining negations** helped compared with
  the selected improved model, but nDCG remained below original TF-IDF. MRR is a
  different objective; inspect all metrics rather than declaring universal wins.
  This is a derived model: keep-feature IDF stays fitted on the corpus, remove
  feature columns from both sides, then renormalize. A fresh-fit fixture verifies
  equivalence. Conversion time reuses the earlier stemmed build and is not an
  end-to-end raw-corpus fitting cost.

## Implementation repair, not another configuration

The first stop-word attempt failed validation because a sparse mask retained
explicit zero entries. No score was reported for that attempt. The correction
eliminates stored zeros before normalization/validation; it does not change the
declared filtering rule. An all-stopword document/query regression test was added.
Original source and failure records are preserved in `failed_attempt_source/`,
`stem_stopwords_failure.json` and the historical `comparison.json`. The completed
three-model aggregate is `comparison_completed.json`; repair provenance is in
`stopword_repair.json`.

All successful runs saved their models, top-100 rankings and 50 per-query metric
rows; every ranking reproduced after reload. No parameter sweeps or per-query
rescues followed. Raw files and original indexes stayed unchanged. All eight
technical/evaluation tests pass. Unjudged top-10 counts, ceiling-aware recall,
per-query deltas and resource summaries are available alongside the rankings.
"""
    (ROOT/"results/exploratory/REPORT.md").write_text(extext)
    sf=json.loads((ROOT.parent/"SciFact/results/final_test/comparison.json").read_text())
    short=f"""# Scientific search results: SciFact and TREC-COVID

## Fixed comparisons, kept separate

SciFact final queries (300, 5,183 papers): original -> log TF + stemming:
nDCG@10 {sf['models']['baseline']['metrics']['nDCG@10']:.4f} -> {sf['models']['improved']['metrics']['nDCG@10']:.4f};
Recall@100 {sf['models']['baseline']['metrics']['Recall@100']:.4f} -> {sf['models']['improved']['metrics']['Recall@100']:.4f};
MRR@10 {sf['models']['baseline']['metrics']['MRR@10']:.4f} -> {sf['models']['improved']['metrics']['MRR@10']:.4f}.
The chosen improvement helped there, but not on the TREC-COVID transfer test.

TREC-COVID: 50 packaged question texts and all 171,332 titles/abstracts. Full
indexes, fixed rankings, per-query metrics, latency, runtime/memory data and
paired uncertainty are saved. No combined cross-dataset accuracy is claimed.

{table(leader)}

The first two TF-IDF configurations are the frozen comparison. Other rows are
exploratory after user authorization; they reuse the 50 queries and are not
independent final evidence. Original TF-IDF is the strongest tested TF-IDF variant
by nDCG here; BM25 is the strongest observed alternative, with higher retrieval
cost. Existing app defaults were not changed.

## What the evidence means

The fixed improved nDCG difference is {ci['mean_delta']:+.4f} (query-bootstrap
95% interval {ci['query_paired_percentile_95']}). MRR's difference interval includes
zero. Shared relevant papers connect all 50 queries, preventing a meaningful
cluster bootstrap; query intervals depend on an independence approximation.
Exploratory selection adds further optimism and multiple-comparison limitations.

Every query has more than 100 supplied relevant papers, so our uncapped
Recall@100 cannot reach 1. Its macro theoretical ceiling is {ceiling:.4f}.
Unjudged papers remain at their ranks with zero metric credit, and are not
confirmed nonrelevant. Average unjudged top-10 counts range from
{min(mean_unjudged.values()):.2f} to {max(mean_unjudged.values()):.2f} across methods.
Judgments label historical topic-paper relevance, not present medical guidance.

Real failure: weather query 2 moves from meteorological papers to metaphorical
“weathering the storm” titles under the selected stemmed model. Query 1 has no
judged top-10 improved hit; query 3's first relevant paper is rank 11, just outside
the main cutoffs. Full examples and observed best-variant gains/regressions are
in `examples.json`; the three weakest are explained in `evaluation/REPORT.md`.

## Deliverables and next decisions

`leaderboard.tsv`, `evaluation/`, `exploratory/` and `examples.json` contain the
numeric evidence. The evaluation adapter cross-checks every library value and
mean; every saved ranking reproduces after model reload. The two raw -1 entries
are explicitly unjudged, and all original artifacts remain preserved. Eight
tests pass. Full build resources are in `full_index_build/REPORT.md`; experiment
and retrieval resources are in each model's summary.

Use `../search_index.py` to try any saved model, and `../REPRODUCING.md` for setup,
verification and fresh-run commands. Suggested Linear comments are in
`LINEAR_UPDATES.md`. Review findings before choosing a deployment model; confirm
any exploratory choice on independent data. No further automatic tuning, paid
services, deployment or external messages were performed.
"""
    (ROOT/"results/SUMMARY.md").write_text(short)
    print(json.dumps(dict(best_observed=best,mean_recall_ceiling=ceiling,weak_queries=weak,best_gain_query=win,best_regression_query=loss,leaderboard=leader),indent=2))


if __name__=="__main__":main()
