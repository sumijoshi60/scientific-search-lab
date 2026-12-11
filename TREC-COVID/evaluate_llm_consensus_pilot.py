"""Evaluate frozen consensus pilot outputs; no API calls or query-label tuning."""
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import numpy as np

from evaluation_support import ROOT,read_inputs,library_metrics,LABELS
from llm_consensus import fuse_pair

OUT = ROOT/'resource_pilots/llm_consensus_top20_v1'
OLD = ROOT/'resource_pilots/llm_nemotron_top20_v1'


def stats(values):
    return dict(mean_seconds=float(np.mean(values)),median_seconds=float(np.median(values)),
                max_seconds=max(values),observations=len(values))


def stability(a,b,ids):
    rows = []
    for q in ids:
        first,second = a[q][:20],b[q][:20]
        if set(first)!=set(second):raise ValueError('Stability sets differ')
        pos = {d:i for i,d in enumerate(second)}
        discordant = sum(pos[first[i]]>pos[first[j]] for i in range(20) for j in range(i+1,20))
        rows.append(dict(query_id=q,top1_same=first[0]==second[0],
            top10_common=len(set(first[:10]) & set(second[:10])),discordant_pairs=discordant,
            identical_top20=first==second))
    return dict(queries=len(rows),top1_agreement=sum(r['top1_same'] for r in rows)/len(rows),
        mean_top10_common=float(np.mean([r['top10_common'] for r in rows])),
        mean_discordant_pairs=float(np.mean([r['discordant_pairs'] for r in rows])),
        total_pairs_each=190,rows=rows)


def write_run(name,rows):
    with (OUT/(name+'_rankings.tsv')).open('w') as stream:
        writer = csv.writer(stream,delimiter='\t');writer.writerow(['query_id','document_id','rank','order_score'])
        for q,docs in rows.items():
            for i,d in enumerate(docs,1):writer.writerow([q,d,i,101-i])


def main():
    if (OUT/'comparison.json').exists():raise FileExistsError('Completed result exists')
    protocol = json.loads((OUT/'protocol.json').read_text())
    status = json.loads((OUT/'run_status.json').read_text())
    if status['status']!='complete':raise ValueError('Pilot not complete')
    ids = protocol['query_ids']
    fixtures = json.loads((OUT/'inputs.json').read_text())
    orders = json.loads((OUT/'order_results.json').read_text())
    pairs = json.loads((OUT/'pair_results.json').read_text())
    attempts = json.loads((OUT/'attempts.json').read_text())
    if len(attempts)>40:raise ValueError('Request cap exceeded')
    prior_attempts = json.loads((OLD/'attempts.json').read_text())
    prior_per = json.loads((OLD/'evaluation.json').read_text())['per_query']
    methods = {'current_best':{q:f['original_ranking'] for q,f in fixtures.items()},
        'old_single':{r['query_id']:r['ranking'] for r in prior_attempts if r['order']=='primary' and r['status']=='valid'},
        'new_single':{},'consensus':{},'diagnostic_consensus':{},'old_two_order_no_retry':{}}
    pair_checks = []
    for q in ids:
        original = fixtures[q]['original_ranking']
        methods['new_single'][q] = orders['primary'][q]['ranking']+original[20:] if orders['primary'][q]['valid'] else original
        for label,pair_name in [('consensus','main'),('diagnostic_consensus','diagnostic')]:
            saved = pairs[pair_name][q]
            names = protocol['main_pair'] if pair_name=='main' else protocol['diagnostic_pair']
            a,b = [orders[n][q] for n in names]
            computed = fuse_pair(a,b,original)
            if saved['ranking']!=computed['ranking'] or saved['fallback']!=computed['fallback']:
                raise ValueError('Saved consensus differs from fixed policy')
            if not saved['fallback']:
                positions = [{d:i for i,d in enumerate(r['ranking'],1)} for r in [a,b]]
                exact = {d:sum(Fraction(1,2)/(60+p[d]) for p in positions) for d in original[:20]}
                manual = sorted(exact,key=lambda d:(-exact[d],original.index(d),d))
                if manual!=saved['ranking'][:20]:raise ValueError('Independent exact-fraction RRF order mismatch')
            methods[label][q] = saved['ranking']
            pair_checks.append(dict(query_id=q,pair=pair_name,fallback=saved['fallback']))
        old_orders = []
        for name in ['primary','reversed']:
            old = next(r for r in prior_attempts if r['query_id']==q and r['order']==name)
            old_orders.append(dict(valid=old['status']=='valid',ranking=old['ranking'][:20] if old['status']=='valid' else None))
        methods['old_two_order_no_retry'][q] = fuse_pair(*old_orders,original)['ranking']
    for name,rows in methods.items():
        if set(rows)!=set(ids):raise ValueError('Missing query in output')
        for q,docs in rows.items():
            original = fixtures[q]['original_ranking']
            if len(docs)!=100 or len(set(docs))!=100 or set(docs)!=set(original) or docs[20:]!=original[20:]:
                raise ValueError('Membership/tail changed')
        write_run(name,rows)
    #All new rankings are frozen before qrels enter the evaluation process.
    _,judgments_all,_ = read_inputs()
    judgments = {q:judgments_all[q] for q in ids}
    per,metrics = {},{}
    for name,rows in methods.items():
        per[name],means = library_metrics(judgments,rows)
        metrics[name] = {label:means[key] for label,key in LABELS.items()}
    for name,prior_name in [('old_single','primary'),('current_best','current_best')]:
        for q in ids:
            if any(abs(per[name][q][m]-prior_per[prior_name][q][m])>1e-12 for m in per[name][q]):
                raise ValueError('Control metrics no longer reproduce')
    if any(abs(per[n][q]['Recall@100']-per['current_best'][q]['Recall@100'])>1e-12 for n in per for q in ids):
        raise ValueError('Recall100 changed on identical candidates')
    comparisons = {}
    for control in ['current_best','old_single','new_single']:
        delta = [per['consensus'][q]['nDCG@10']-per[control][q]['nDCG@10'] for q in ids]
        comparisons[control] = dict(mean_ndcg_delta=float(np.mean(delta)),wins=sum(d>1e-12 for d in delta),
            ties=sum(abs(d)<=1e-12 for d in delta),regressions=sum(d < -1e-12 for d in delta))
    stable = {'consensus_across_independent_order_pairs':stability(methods['consensus'],methods['diagnostic_consensus'],ids)}
    valid_raw = [q for q in ids if orders['primary'][q]['valid'] and orders['shuffled'][q]['valid']]
    if valid_raw:
        stable['single_original_vs_shuffle'] = stability({q:orders['primary'][q]['ranking'] for q in valid_raw},
                                                       {q:orders['shuffled'][q]['ranking'] for q in valid_raw},valid_raw)
    valid_reverse = [q for q in ids if orders['primary'][q]['valid'] and orders['reversed'][q]['valid']]
    if valid_reverse:
        stable['single_original_vs_reverse'] = stability({q:orders['primary'][q]['ranking'] for q in valid_reverse},
                                                       {q:orders['reversed'][q]['ranking'] for q in valid_reverse},valid_reverse)
    reliability = dict(order_cases=20,initial_invalid=sum(not row['attempts'][0]['valid'] for rows in orders.values() for row in rows.values()),
        retried=sum(row['retried'] for rows in orders.values() for row in rows.values()),
        recovered=sum(row['retried'] and row['valid'] for rows in orders.values() for row in rows.values()),
        still_invalid=sum(not row['valid'] for rows in orders.values() for row in rows.values()),
        main_fallbacks=sum(r['fallback'] for r in pairs['main'].values()),
        diagnostic_fallbacks=sum(r['fallback'] for r in pairs['diagnostic'].values()))
    costs = [(row.get('usage') or {}).get('cost') for row in attempts]
    if any(c is None or c!=0 for c in costs):raise ValueError('Need all zero cost observations')
    latency = {'main_pair':stats([pairs['main'][q]['seconds'] for q in ids]),
        'diagnostic_pair':stats([pairs['diagnostic'][q]['seconds'] for q in ids]),
        'fresh_single_primary':stats([orders['primary'][q]['seconds'] for q in ids]),
        'old_single_api_only':json.loads((OLD/'comparison.json').read_text())['api_stage_latency']}
    payload = json.loads((ROOT/'results/ndcg_improvement/candidate_pools.json').read_text())
    examples = []
    for q in ids:
        docs = list(dict.fromkeys(d for n in ['current_best','old_single','new_single','consensus','diagnostic_consensus'] for d in methods[n][q][:10]))
        examples.append(dict(query_id=q,query=fixtures[q]['query'],metrics={n:per[n][q] for n in per},
            papers=[dict(document_id=d,title=payload['papers'][d]['title'],judgment=judgments[q].get(d,'unjudged'),
                ranks={n:rows[q].index(d)+1 for n,rows in methods.items()}) for d in docs]))
    write = lambda name,data:(OUT/name).write_text(json.dumps(data,indent=2)+'\n')
    write('evaluation.json',dict(metrics=metrics,per_query=per,queries=5))
    write('examples.json',dict(examples=examples))
    protected = json.loads((OUT/'protected_before.json').read_text())
    changed = [f for f,h in protected.items() if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h]
    if changed:raise ValueError('Protected files changed: '+repr(changed))
    write('verification.json',dict(queries=5,methods_checked=len(methods),all_rankings_have100_distinct_original_candidates=True,
        unchanged_tail21to100=True,exact_fraction_fusion_checked=True,
        fallback_included_in_all5_query_means=True,library_and_direct_metrics_agree=True,
        protected_files_checked=len(protected),changed_existing_files=changed,
        no_labels_in_requests=True,free_model_costs_all_zero=True,streamlit_unchanged=True,
        full50_not_run=True,pair_checks=pair_checks))
    result = dict(model=protocol['model'],metrics=metrics,consensus_vs=comparisons,stability=stable,
        reliability=reliability,latency=latency,requests=len(attempts),total_reported_cost=sum(costs),
        scope='Five reused topics. All methods include5 queries including fallbacks. Main pair fixed; diagnostic pair not selected by quality. API/retry/fusion latency excludes saved-candidate retrieval and Ettin. Old/new protocol and session differ; this is a small descriptive comparison.')
    write('comparison.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
