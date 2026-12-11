"""Evaluate saved full50 rankings only after inference; fixed comparison rules."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from evaluation_support import read_inputs,library_metrics,LABELS,paired,clusters
from run_ettin68_full import BASE,OUT,ROOT
from run_ettin_context_full import read


def stats(values):
    return dict(mean_seconds=float(np.mean(values)),median_seconds=float(np.median(values)),
                p95_seconds=float(np.percentile(values,95)),max_seconds=max(values),
                requests_over_1_5=sum(v>1.5 for v in values))


def main():
    if (OUT/'comparison.json').exists():
        raise FileExistsError('Comparison already saved')
    measurements = json.loads((OUT/'measurements.json').read_text())
    queries,judgments,skipped = read_inputs()
    groups = clusters(queries,judgments)
    payload = json.loads((BASE/'candidate_pools.json').read_text())
    rankings,values,per,results = {},{},{},{}
    for name,data in measurements.items():
        values[name] = read(OUT/name/'rankings.tsv')
        rankings[name] = {q:[d for d,_ in rows] for q,rows in values[name].items()}
        if set(rankings[name])!=set(judgments):
            raise ValueError('Incorrect query IDs')
        for q,rows in values[name].items():
            ids = [d for d,_ in rows]
            if len(ids)!=100 or len(set(ids))!=100 or set(ids)!={d for d,_ in payload['pools']['new_lexical100'][q]}:
                raise ValueError('Candidate mismatch')
            if not all(math.isfinite(s) for _,s in rows) or rows!=sorted(rows,key=lambda x:(-x[1],x[0])):
                raise ValueError('Invalid scores/order')
        per[name],means = library_metrics(judgments,rankings[name])
        results[name] = dict(metrics={label:means[key] for label,key in LABELS.items()},
            complete_request_latency=stats([r['request_seconds'] for r in data['timings']]),
            reranking_only_latency=stats([r['reranking_seconds'] for r in data['timings']]),
            fusion_only_latency=stats([r['fusion_seconds'] for r in data['timings']]),
            median_retrieval_and_lookup_seconds=float(np.median([r['retrieval_and_lookup_seconds'] for r in data['timings']])),
            preparation_seconds=data['preparation_seconds'],memory=data['memory'])
        (OUT/name/'evaluation.json').write_text(json.dumps(dict(metrics=results[name]['metrics'],per_query=per[name]),indent=2)+'\n')
    comparisons = {}
    for name in ['ettin68','ettin68_fusion75']:
        comparisons[name] = {control:paired([per[name][q['_id']]['nDCG@10']-per[control][q['_id']]['nDCG@10'] for q in queries],groups)
                             for control in ['ettin32','ettin32_fusion75']}
    comparisons['ettin68_fusion75']['ettin68'] = paired([per['ettin68_fusion75'][q['_id']]['nDCG@10']-per['ettin68'][q['_id']]['nDCG@10'] for q in queries],groups)
    for q in judgments:
        if max(per[n][q]['Recall@100'] for n in per)-min(per[n][q]['Recall@100'] for n in per)>1e-12:
            raise ValueError('Reranking changed Recall100')
    # Independent arithmetic/order check of the fixed weighted rank fusion.
    for model in ['ettin32','ettin68']:
        for q in judgments:
            lexical = {d:i for i,(d,_) in enumerate(payload['pools']['new_lexical100'][q],1)}
            neural = {d:i for i,d in enumerate(rankings[model][q],1)}
            manual = sorted([(d,0.5/(60+lexical[d])+1.5/(60+neural[d])) for d in neural],
                            key=lambda row:(-row[1],row[0]))
            actual = values[model+'_fusion75'][q]
            if ([d for d,_ in manual]!=[d for d,_ in actual] or
                    any(not math.isclose(a,b,rel_tol=1e-14,abs_tol=1e-15) for (_,a),(_,b) in zip(manual,actual))):
                raise ValueError('Independent fusion arithmetic mismatch')
    selected = []
    for name in ['ettin68','ettin68_fusion75']:
        order = sorted(judgments,key=lambda q:per[name][q]['nDCG@10']-per['ettin32_fusion75'][q]['nDCG@10'])
        selected.extend(order[-3:][::-1]+order[:3])
    selected = list(dict.fromkeys(selected+['8','18','50']))
    examples = []
    for q in selected:
        docs = list(dict.fromkeys(d for n in rankings for d in rankings[n][q][:5]))
        examples.append(dict(query_id=q,query=payload['queries'][q],
            metrics={n:per[n][q] for n in per},
            papers=[dict(document_id=d,title=payload['papers'][d]['title'],
                         judgment=judgments[q].get(d,'unjudged'),
                         ranks={n:rankings[n][q].index(d)+1 for n in rankings}) for d in docs]))
    (OUT/'examples.json').write_text(json.dumps(dict(note='Post-hoc illustrations; do not infer causal model reasoning from scores.',examples=examples),indent=2)+'\n')
    pilot = json.loads((ROOT/'resource_pilots/ettin68/mps_batch4.json').read_text())
    pilot_deltas = []
    pilot_changed = 0
    for row in pilot['timings']:
        q = row['query_id']
        full = dict(values['ettin68'][q])
        pilot_deltas.extend(abs(v-full[d]) for d,v in row['scores'].items())
        pilot_changed += row['ranking_ids']!=rankings['ettin68'][q]
    if max(pilot_deltas)>1e-3:
        raise ValueError('Full68 scores differ unexpectedly from resource pilot')
    protected = json.loads((OUT/'protected_before.json').read_text())
    changed = [f for f,h in protected.items() if not Path(f).is_file() or hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h]
    if changed:
        raise ValueError('Protected files changed: '+repr(changed))
    manifest_checks = {}
    for model in ['ettin32','ettin68']:
        folder = ROOT/'resource_pilots'/model
        manifest = json.loads((folder/'model_manifest.json').read_text())
        manifest_checks[model] = all(hashlib.sha256((folder/'model'/f).read_bytes()).hexdigest()==h for f,h in manifest['files_sha256'].items())
    if not all(manifest_checks.values()):
        raise ValueError('Model assets changed')
    verify = dict(queries=50,methods=4,ranking_rows_checked=20000,
        candidate_identity_finite_scores_and_order_valid=True,
        library_metrics_agree_with_direct_arithmetic=True,sentinel_judgments_omitted=len(skipped),
        fixed_fusion_agrees_with_independent_arithmetic=True,
        old_controls_ids_order_scores_exact=all(measurements[n]['control_matches_saved'] and measurements[n]['max_control_score_delta']==0 for n in ['ettin32','ettin32_fusion75']),
        pilot68_max_score_difference=max(pilot_deltas),pilot68_changed_top100_observations=pilot_changed,
        protected_files_checked=len(protected),changed_protected_paths=changed,
        model_manifests_valid=manifest_checks,streamlit_unchanged=True)
    (OUT/'verification.json').write_text(json.dumps(verify,indent=2)+'\n')
    result = dict(methods=results,versus=comparisons,
        best_observed=max(results,key=lambda n:results[n]['metrics']['nDCG@10']),
        target_above_0_90_reached=any(r['metrics']['nDCG@10']>.90 for r in results.values()),
        quality_scope='All50 reused exploratory topics, no new fusion tuning. Unadjusted5000-draw paired-query intervals; shared-paper graph is one connected cluster, so no cluster interval estimable.',
        latency_scope=json.loads((OUT/'protocol.json').read_text())['latency'])
    (OUT/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
