"""Quality/latency comparison after inference; labels stay out of model workers."""
import json

import numpy as np

from evaluation_support import ROOT,read_inputs,library_metrics,LABELS,paired,clusters
from run_ettin_context_full import read

BASE = ROOT/'results/ndcg_improvement'
OUT = BASE/'ettin_context_full_v1'


def stats(values):
    return dict(median_seconds=float(np.median(values)),mean_seconds=float(np.mean(values)),
        p95_seconds=float(np.percentile(values,95)),max_seconds=max(values),
        requests_over1_5=sum(v>1.5 for v in values))


def main():
    if (OUT/'comparison.json').exists():raise FileExistsError('Comparison already saved')
    queries,judgments,_ = read_inputs()
    measurements = json.loads((OUT/'measurements.json').read_text())
    groups = clusters(queries,judgments)
    all_per,rankings,results = {},{},{}
    for name,data in measurements.items():
        scores = read(OUT/name/'rankings.tsv')
        rankings[name] = {q:[doc for doc,_ in rows] for q,rows in scores.items()}
        all_per[name],means = library_metrics(judgments,rankings[name])
        result = dict(metrics={n:means[k] for n,k in LABELS.items()},
            complete_request_latency=stats([row['request_seconds'] for row in data['timings']]),
            preparation_seconds=data['preparation_seconds'],memory=data['memory'])
        if name in {'whole1024','passages512'}:
            result['reranking_only_latency'] = stats([row['reranking_seconds'] for row in data['timings']])
            result['total_model_pairs'] = sum(row['trace']['pairs'] for row in data['timings'])
        results[name] = result
        (OUT/name/'evaluation.json').write_text(json.dumps(dict(metrics=result['metrics'],per_query=all_per[name]),indent=2)+'\n')
    comparisons = {}
    for name in ['whole1024','passages512']:
        comparisons[name] = {control:paired([all_per[name][q['_id']]['nDCG@10']-all_per[control][q['_id']]['nDCG@10']
                                              for q in queries],groups)
                             for control in ['ettin512','ettin_fusion75']}
    payload = json.loads((BASE/'candidate_pools.json').read_text())
    preflight = json.loads((OUT/'preflight.json').read_text())
    selected = []
    for name in ['whole1024','passages512']:
        order = sorted(payload['queries'],key=lambda q:all_per[name][q]['nDCG@10']-all_per['ettin512'][q]['nDCG@10'])
        selected.extend(order[-3:][::-1]+order[:3])
    selected = list(dict.fromkeys(selected+['18','8','12','15','46','47']))
    examples = []
    for q in selected:
        ids = list(dict.fromkeys(doc for name in rankings for doc in rankings[name][q][:10]))
        if q=='18' and '8ko7mmu3' not in ids:ids.append('8ko7mmu3')
        examples.append(dict(query_id=q,query=payload['queries'][q],
            metrics={name:per[q] for name,per in all_per.items()},
            papers=[dict(document_id=doc,title=payload['papers'][doc]['title'],
                         judgment=judgments[q].get(doc,'unjudged'),
                         full_pair_tokens=preflight['queries'][q]['papers'][doc]['full_pair_tokens'],
                         ranks={name:rows[q].index(doc)+1 for name,rows in rankings.items()}) for doc in ids]))
    (OUT/'examples.json').write_text(json.dumps(dict(note='Post-hoc illustrations, not query-specific tuning or independent confirmation.',examples=examples),indent=2)+'\n')
    report = dict(methods=results,versus=comparisons,
        observed_best=max(results,key=lambda n:results[n]['metrics']['nDCG@10']),
        target_above0_90_reached=any(v['metrics']['nDCG@10']>.90 for v in results.values()),
        scope='All50 reused topics, fixed standalone variants, no new fusion tuning. Exploratory unadjusted paired-query intervals; shared-paper groups form one connected cluster.',
        timing='Four independent complete warmed50-query engine runs including actual PostgreSQL/retrieval/IPC/inference/aggregation/fusion. Loading and browser rendering excluded.')
    (OUT/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
