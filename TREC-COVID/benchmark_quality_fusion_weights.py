"""Shared-upstream timing avoids repeating identical neural work per weight."""
import csv
import json
from time import perf_counter

import numpy as np

from compare_quality_fusion_weights import OUT, RUN, read
from evaluation_support import read_inputs
from weighted_quality_fusion import PERCENTAGES, apply_weight, WeightedQualitySearch


def stats(values):
    return dict(median=float(np.median(values)), p95=float(np.percentile(values,95)),
                maximum=max(values), over_1500=sum(v > 1500 for v in values))


def main():
    if (OUT/'latency.json').exists():
        raise FileExistsError('Timing already saved')
    queries, _, _ = read_inputs()
    expected = {p:read(OUT/f'minilm_{p}/rankings.tsv') for p in PERCENTAGES}
    neural_expected = read(RUN/'minilm_new_lexical100_mps/rankings.tsv')
    selected = json.loads((OUT/'comparison.json').read_text())['selected_minilm_percent']
    engine = WeightedQualitySearch()
    common = []
    fusion = {p:[] for p in PERCENTAGES}
    max_neural_delta = 0.
    max_fusion_delta = 0.
    checks = 0
    try:
        start = perf_counter()
        engine.base.search('scientific coronavirus treatment', 'minilm', 100)
        engine.base.search('coronavirus origins and initial symptoms', 'minilm', 100)
        preparation = perf_counter()-start
        for i,query in enumerate(queries,1):
            q = query['_id']
            start = perf_counter()
            base = engine.base.search(query['text'], 'minilm', 100)
            upstream_ms = (perf_counter()-start)*1000
            common.append(upstream_ms)
            if base['ranking_ids'] != [d for d,_ in neural_expected[q]]:
                raise ValueError('Fresh neural ranking changed: '+q)
            max_neural_delta = max(max_neural_delta, max(abs(a-b) for a,(_,b) in
                                   zip(base['ranking_scores'],neural_expected[q])))
            for percent in PERCENTAGES:
                result = apply_weight(base, percent, 10)
                if result['ranking_ids'] != [d for d,_ in expected[percent][q]]:
                    raise ValueError('Fresh weighted ranking changed')
                delta = max(abs(a-b) for a,(_,b) in zip(result['ranking_scores'],expected[percent][q]))
                max_fusion_delta = max(max_fusion_delta, delta)
                if delta > 1e-12:
                    raise ValueError('Fresh weighted scores changed')
                fusion[percent].append(result['fusion_seconds']*1000)
                checks += 1
            if i%10 == 0:
                print('Shared fresh inference', i, '/50', flush=True)
        # Real standalone wrapper requests corroborate the shared-stage estimates.
        # Fixed spread across the topic list, alternating control/selected order.
        sampled = []
        samples = [queries[i] for i in [0,11,24,37,49]]
        for i,query in enumerate(samples):
            order = [50, selected] if i%2 == 0 else [selected,50]
            for percent in dict.fromkeys(order):
                result = engine.search(query['text'],percent,10)
                wanted = expected[percent][query['_id']]
                if result['ranking_ids'] != [d for d,_ in wanted]:
                    raise ValueError('Standalone request order changed')
                if any(abs(a-b)>1e-12 for a,(_,b) in zip(result['ranking_scores'], wanted)):
                    raise ValueError('Standalone request scores changed')
                sampled.append(dict(query_id=query['_id'], minilm_percent=percent,
                                    request_ms=result['request_seconds']*1000,
                                    fusion_ms=result['fusion_seconds']*1000))
            print('Standalone wrapper',query['_id'],'verified',flush=True)
        result = dict(preparation_seconds=preparation, queries=50,
            common_upstream_ms=stats(common),
            by_minilm_percent={str(p):dict(
                fusion_ms=stats(fusion[p]),
                shared_stage_request_estimate_ms=stats([a+b for a,b in zip(common,fusion[p])]),
                query_fusion_ms=fusion[p]) for p in PERCENTAGES},
            common_query_upstream_ms=common, standalone_sample_requests=sampled,
            standalone_sample_stats={str(p):stats([x['request_ms'] for x in sampled if x['minilm_percent']==p])
                                     for p in {50,selected}},
            checked_weighted_rankings=checks, full_candidate_depth=100,
            max_neural_score_delta=max_neural_delta, max_weighted_score_delta=max_fusion_delta,
            ranking_order_changes=0,
            timing_scope='50 fresh upstream requests (retrieval, PostgreSQL, IPC, MiniLM) shared by all four weight variants. Each per-weight total adds its measured fusion cost; these totals are critical-path estimates, not four independent request runs. Separate fixed five-topic standalone requests verify control and selected wrapper. Preparation and browser rendering excluded.')
        (OUT/'latency.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({p:result['by_minilm_percent'][p]['shared_stage_request_estimate_ms']
                          for p in result['by_minilm_percent']},indent=2),flush=True)
    finally:
        engine.close()


if __name__ == '__main__':
    main()
