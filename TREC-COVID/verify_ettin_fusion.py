"""Validate cached reconstruction and measure fusion after neural timing ends."""
import hashlib
import json
import math
from pathlib import Path
import statistics

from compare_ettin_fusion import BASE,OUT,read
from ettin_rank_fusion import PERCENTAGES,apply_ettin_fusion


def quantile(values,q):
    values = sorted(values)
    p = (len(values)-1)*q
    i = int(p)
    return values[i]+(values[min(i+1,len(values)-1)]-values[i])*(p-i)


def main():
    timing = json.loads((OUT/'latency.json').read_text())
    if (OUT/'verification.json').exists():
        raise FileExistsError('Verification already saved')
    source = read(BASE/'ettin32_full_v1/ettin/rankings.tsv')
    payload = json.loads((BASE/'candidate_pools.json').read_text())
    expected = {p:read(OUT/f'ettin_{p}/rankings.tsv') for p in PERCENTAGES}
    inputs = {}
    checked = 0
    for q,rows in source.items():
        lexical = {d:(i+1,s) for i,(d,s) in enumerate(payload['pools']['new_lexical100'][q])}
        inputs[q] = dict(query=payload['queries'][q],candidates=100,results=[
            dict(document_id=d,rank=i+1,score=s,hybrid_rank=lexical[d][0],hybrid_score=lexical[d][1],
                 **payload['papers'][d]) for i,(d,s) in enumerate(rows)])
        for percent in PERCENTAGES:
            result = apply_ettin_fusion(inputs[q],percent,10)
            wanted = expected[percent][q]
            assert result['ranking_ids']==[d for d,_ in wanted]
            assert result['ranking_scores']==[s for _,s in wanted]
            assert [r['document_id'] for r in result['results']]==result['ranking_ids'][:10]
            assert all(math.isfinite(v) for v in result['ranking_scores'])
            checked += 1
    times = {p:[] for p in PERCENTAGES}
    for repeat in range(20):
        for i,base in enumerate(inputs.values()):
            shift = (repeat+i)%3
            for p in PERCENTAGES[shift:]+PERCENTAGES[:shift]:
                times[p].append(apply_ettin_fusion(base,p,10)['fusion_seconds']*1000)
    micro = {str(p):dict(samples=len(v),median_ms=statistics.median(v),p95_ms=quantile(v,.95),max_ms=max(v))
             for p,v in times.items()}
    (OUT/'fusion_microbenchmark.json').write_text(json.dumps(dict(by_ettin_percent=micro,
        scope='Cached fusion only, including reconstruction/result construction. 20 rotated passes over 50 saved100-candidate inputs; no database or neural work. Not complete request latency.'),indent=2)+'\n')
    protected = json.loads((OUT/'protected_before.json').read_text())
    changed = [f for f,h in protected.items() if not Path(f).exists() or hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h]
    assert not changed,changed
    assert all(r['all_ids_order_scores_match_saved'] and r['maximum_score_delta']==0 for r in timing['routes'].values())
    (OUT/'verification.json').write_text(json.dumps(dict(cached_reconstructions_checked=checked,
        live_complete_requests_checked=150,rank_depth=100,all_ids_order_scores_match_saved=True,
        existing_files_checked=len(protected),changed_existing_files=changed,
        original_apps_models_and_results_preserved=True,
        metric_checks='Established ir_measures providers plus direct arithmetic for all50 queries'),indent=2)+'\n')
    print('Verified',checked,'cached reconstructions,150 live requests and',len(protected),'preserved files')
    print('Fusion median ms:',{p:round(d['median_ms'],4) for p,d in micro.items()})


if __name__=='__main__':
    main()
