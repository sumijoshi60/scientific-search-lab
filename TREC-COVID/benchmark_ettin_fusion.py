"""Independent serial latency runs for the selected fusion and two controls."""
import csv
import json
from time import perf_counter

import numpy as np

from compare_ettin_fusion import BASE,OUT,read
from ettin_quality_search import EttinQualitySearch
from ettin_rank_fusion import EttinFusionSearch
from weighted_quality_fusion import WeightedQualitySearch


def stats(values):
    return dict(median_seconds=float(np.median(values)),mean_seconds=float(np.mean(values)),
                p95_seconds=float(np.percentile(values,95)),max_seconds=max(values),
                requests_over_1_5=sum(t>1.5 for t in values))


def main():
    if (OUT/'latency.json').exists():
        raise FileExistsError('Latency already measured')
    selected = json.loads((OUT/'comparison.json').read_text())['selected_ettin_percent']
    queries = sorted([json.loads(line) for line in (BASE.parents[1]/'data/raw/queries.jsonl').read_text().splitlines()],
                     key=lambda q:int(q['_id']))
    if [q['_id'] for q in queries]!=[str(i) for i in range(1,51)]:
        raise ValueError('Need all50 fixed queries')
    references = {
        'ettin_alone':read(BASE/'ettin32_full_v1/ettin/rankings.tsv'),
        'ettin_fusion':read(OUT/f'ettin_{selected}/rankings.tsv'),
        'best_minilm_fusion':read(BASE/'fusion_weights_v1/minilm_60/rankings.tsv')}
    report = {}
    for method in references:
        engine = (EttinQualitySearch() if method=='ettin_alone' else
                  EttinFusionSearch() if method=='ettin_fusion' else WeightedQualitySearch())
        def search(query):
            if method=='ettin_alone':return engine.search(query,10)
            if method=='ettin_fusion':return engine.search(query,selected,10)
            return engine.search(query,60,10)
        times = []
        max_delta = 0.
        try:
            start = perf_counter()
            search('scientific coronavirus treatment')
            search('coronavirus origins and initial symptoms')
            preparation = perf_counter()-start
            for i,q in enumerate(queries,1):
                actual = search(q['text'])
                expected = references[method][q['_id']]
                if len(actual['ranking_ids'])!=100 or actual['ranking_ids']!=[d for d,_ in expected]:
                    raise ValueError('Live ranking changed: '+q['_id'])
                delta = max(abs(a-b) for a,(_,b) in zip(actual['ranking_scores'],expected))
                max_delta = max(max_delta,delta)
                if delta>1e-12:raise ValueError('Live scores changed')
                times.append(dict(query_id=q['_id'],**{k:v for k,v in actual.items() if k.endswith('_seconds')}))
                if i%10==0:print(method,i,'/50',flush=True)
            report[method] = dict(latency=stats([r['request_seconds'] for r in times]),
                preparation_seconds=preparation,timings=times,all_ids_order_scores_match_saved=True,
                maximum_score_delta=max_delta)
            (OUT/'latency.partial.json').write_text(json.dumps(report,indent=2)+'\n')
            print(method,report[method]['latency'],flush=True)
        finally:
            engine.close()
    (OUT/'latency.json').write_text(json.dumps(dict(selected_ettin_percent=selected,routes=report,
        scope='Three independent serial fresh50-query complete warmed top10 engine runs; BM25, PostgreSQL, IPC, neural scoring and fusion included. Preparation and browser rendering excluded. Only selected Ettin fusion receives a full route timing run.'),indent=2)+'\n')


if __name__=='__main__':
    main()
