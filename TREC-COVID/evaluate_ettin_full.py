"""Compare frozen candidate-set rankings using supplied judgments, after inference."""
import csv
import json

import numpy as np

from evaluation_support import ROOT, read_inputs, library_metrics, LABELS, paired, clusters

OUT = ROOT/'results/ndcg_improvement/ettin32_full_v1'


def read(path):
    rows = {}
    for row in csv.DictReader(path.open(),delimiter='\t'):
        rows.setdefault(row['query_id'],[]).append(row['document_id'])
    return rows


def latency(values):
    return dict(median_seconds=float(np.median(values)),mean_seconds=float(np.mean(values)),
                p95_seconds=float(np.percentile(values,95)),max_seconds=max(values),
                requests_over_1_5=sum(t>1.5 for t in values))


def main():
    if (OUT/'comparison.json').exists():
        raise FileExistsError('Comparison already exists')
    measurements = json.loads((OUT/'measurements.json').read_text())
    queries,judgments,_ = read_inputs()
    groups = clusters(queries,judgments)
    per = {}
    results = {}
    rankings = {}
    for method in ['ettin','minilm','best_fusion']:
        rankings[method] = read(OUT/method/'rankings.tsv')
        if set(rankings[method])!=set(judgments):
            raise ValueError('Need all 50 queries')
        per[method],means = library_metrics(judgments,rankings[method])
        results[method] = dict(metrics={label:means[key] for label,key in LABELS.items()},
            complete_request_latency=latency([r['request_seconds'] for r in measurements[method]['timings']]),
            preparation_seconds=measurements[method]['preparation_seconds'],
            median_retrieval_and_lookup_seconds=float(np.median([r['retrieval_and_lookup_seconds']
                for r in measurements[method]['timings']])),memory=measurements[method]['memory'])
        if method=='ettin':
            results[method]['reranking_only_latency'] = latency([r['reranking_seconds'] for r in measurements[method]['timings']])
        (OUT/method/'evaluation.json').write_text(json.dumps(dict(metrics=results[method]['metrics'],
            per_query=per[method]),indent=2)+'\n')
    comparisons = {}
    for control in ['minilm','best_fusion']:
        deltas = [per['ettin'][q['_id']]['nDCG@10']-per[control][q['_id']]['nDCG@10'] for q in queries]
        comparisons[control] = paired(deltas,groups)
    payload = json.loads((ROOT/'results/ndcg_improvement/candidate_pools.json').read_text())
    ordered = sorted(payload['queries'],key=lambda q:per['ettin'][q]['nDCG@10']-per['best_fusion'][q]['nDCG@10'])
    selected = list(dict.fromkeys(ordered[-3:][::-1]+ordered[:3]+['3','8','9','12','15','18','46']))
    examples = []
    for q in selected:
        ids = list(dict.fromkeys(rankings['ettin'][q][:5]+rankings['best_fusion'][q][:5]))
        papers = []
        for doc in ids:
            papers.append(dict(document_id=doc,title=payload['papers'][doc]['title'],
                judgment=judgments[q].get(doc,'unjudged'),
                ranks={m:rankings[m][q].index(doc)+1 for m in rankings}))
        examples.append(dict(query_id=q,query=payload['queries'][q],
            per_query_metrics={m:per[m][q] for m in per},papers=papers))
    (OUT/'examples.json').write_text(json.dumps(dict(
        note='Post-hoc illustrations of wins, losses and familiar queries, not independent evidence; rankings were not changed based on these examples.',
        examples=examples),indent=2)+'\n')
    report = dict(methods=results,ettin_vs=comparisons,
        target_above_0_90_reached=results['ettin']['metrics']['nDCG@10']>.90,
        evaluation_scope='50 reused exploratory topics; no model training, per-query rules, new fusion tuning, or independent held-out confirmation. Query-paired bootstrap intervals are unadjusted; shared-paper graph has one cluster.',
        latency_scope='Three independent sequential 50-query complete warmed engine runs, not summed cached stage estimates. No browser rendering or preparation in request latency.')
    (OUT/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
