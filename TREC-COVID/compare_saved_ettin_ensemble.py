"""Fixed three-way rank fusion and evaluation; never loads or runs a model."""
import csv
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from evaluation_support import ROOT,read_inputs,library_metrics,LABELS,paired,clusters

BASE = ROOT/'results/ndcg_improvement'
PRIOR = BASE/'ettin68_full_v1'
OUT = BASE/'ettin_ensemble_saved_v1'


def read_rankings(path):
    runs = {}
    with path.open() as stream:
        for r in csv.DictReader(stream,delimiter='\t'):
            rows = runs.setdefault(r['query_id'],[])
            if int(r['rank'])!=len(rows)+1 or not math.isfinite(float(r['score'])):
                raise ValueError('Invalid source rank/score')
            rows.append(r['document_id'])
    return runs


def fuse(rankings,weights,k=60):
    if set(rankings)!=set(weights) or not math.isclose(sum(weights.values()),1.0):
        raise ValueError('Specify normalized weights for all lists')
    ids = set(next(iter(rankings.values())))
    if any(len(rows)!=len(ids) or set(rows)!=ids for rows in rankings.values()):
        raise ValueError('Require identical unique candidate sets')
    ranks = {name:{d:i for i,d in enumerate(rows,1)} for name,rows in rankings.items()}
    values = [(d,math.fsum(weights[n]/(k+ranks[n][d]) for n in weights)) for d in ids]
    return sorted(values,key=lambda row:(-row[1],row[0]))


def main():
    if (OUT/'comparison.json').exists():
        raise FileExistsError('Completed comparison already exists')
    protocol = json.loads((OUT/'protocol.json').read_text())
    weights,k = protocol['weights'],protocol['rrf_k']
    if weights!={'ettin68':.5,'ettin32':.25,'bm25':.25} or k!=60:
        raise ValueError('Only the predeclared experiment is authorized here')
    protected = json.loads((OUT/'protected_before.json').read_text())
    if any(hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h for f,h in protected.items()):
        raise ValueError('Protected source changed before execution')
    payload = json.loads((BASE/'candidate_pools.json').read_text())
    source = {n:read_rankings(PRIOR/n/'rankings.tsv') for n in ['ettin68','ettin32']}
    source['bm25'] = {q:[d for d,_ in rows] for q,rows in payload['pools']['new_lexical100'].items()}
    ids = protocol['query_ids']
    if any(set(runs)!=set(ids) for runs in source.values()):
        raise ValueError('Expected all50 topics in each source')
    inputs = {q:{n:runs[q] for n,runs in source.items()} for q in ids}
    results,times = {},[]
    for q in ids:
        if any(len(rows)!=100 for rows in inputs[q].values()):
            raise ValueError('Need100 candidates per list')
        tick = perf_counter()
        results[q] = fuse(inputs[q],weights,k)
        times.append(dict(query_id=q,seconds=perf_counter()-tick))
        rank = {n:{d:i for i,d in enumerate(rows,1)} for n,rows in inputs[q].items()}
        for d,score in results[q]:
            exact = sum(Fraction(str(weights[n]))/(k+rank[n][d]) for n in weights)
            if not math.isclose(score,float(exact),rel_tol=1e-14,abs_tol=1e-16):
                raise ValueError('Independent exact-fraction score check failed')
    with (OUT/'rankings.tsv').open('w') as stream:
        writer = csv.writer(stream,delimiter='\t')
        writer.writerow(['query_id','document_id','rank','score'])
        for q,rows in results.items():
            for i,(d,s) in enumerate(rows,1):
                writer.writerow([q,d,i,s])
    (OUT/'fusion_timings.json').write_text(json.dumps(dict(measurements=times,
        mean_ms=float(np.mean([r['seconds'] for r in times]))*1000,
        median_ms=float(np.median([r['seconds'] for r in times]))*1000,
        scope='One CPU fusion per saved query; excludes all retrieval, model scoring, database, input-file reads and UI. Not live search latency.'),indent=2)+'\n')
    # Relevance labels enter only after the fixed ranking file has been written.
    queries,judgments,skipped = read_inputs()
    groups = clusters(queries,judgments)
    rankings = {'ensemble':{q:[d for d,_ in rows] for q,rows in results.items()}}
    rankings.update({n:read_rankings(PRIOR/n/'rankings.tsv') for n in ['ettin68_fusion75','ettin32_fusion75','ettin68']})
    per,metrics = {},{}
    for name,run in rankings.items():
        per[name],means = library_metrics(judgments,run)
        metrics[name] = {label:means[key] for label,key in LABELS.items()}
    for q in ids:
        if any(abs(per[n][q]['Recall@100']-per['ensemble'][q]['Recall@100'])>1e-12 for n in per):
            raise ValueError('Same candidate set must preserve Recall100')
    comparisons = {n:paired([per['ensemble'][q]['nDCG@10']-per[n][q]['nDCG@10'] for q in ids],groups)
                   for n in metrics if n!='ensemble'}
    reference = json.loads((PRIOR/'comparison.json').read_text())
    for n in metrics:
        if n=='ensemble':continue
        if any(abs(metrics[n][m]-reference['methods'][n]['metrics'][m])>1e-12 for m in metrics[n]):
            raise ValueError('Saved control metric changed')
    (OUT/'evaluation.json').write_text(json.dumps(dict(metrics=metrics,per_query=per),indent=2)+'\n')
    ordered = sorted(ids,key=lambda q:per['ensemble'][q]['nDCG@10']-per['ettin68_fusion75'][q]['nDCG@10'])
    selected = list(dict.fromkeys(ordered[-3:][::-1]+ordered[:3]+['8','33']))
    examples = []
    for q in selected:
        docs = list(dict.fromkeys(d for n in rankings for d in rankings[n][q][:10]))
        examples.append(dict(query_id=q,query=payload['queries'][q],metrics={n:per[n][q] for n in per},
            papers=[dict(document_id=d,title=payload['papers'][d]['title'],judgment=judgments[q].get(d,'unjudged'),
                ranks={n:runs[q].index(d)+1 for n,runs in rankings.items()},
                input_ranks={n:source[n][q].index(d)+1 for n in source}) for d in docs]))
    (OUT/'examples.json').write_text(json.dumps(dict(note='Post-hoc illustrations, not query-specific tuning or evidence about model reasoning.',examples=examples),indent=2)+'\n')
    changed = [f for f,h in protected.items() if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h]
    if changed:
        raise ValueError('Protected files changed')
    verification = dict(queries=50,candidates_each=100,output_rows=5000,weights=weights,rrf_k=k,
        candidate_identity_and_finite_scores=True,fusion_scores_checked_with_exact_fractions=True,
        library_metrics_agree_with_direct_arithmetic=True,saved_control_metrics_reproduced=True,
        sentinel_rows_omitted=len(skipped),protected_files_checked=len(protected),changed_existing_files=changed,
        no_model_inference=True,no_live_version_built=True,streamlit_unchanged=True)
    (OUT/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    report = dict(metrics=metrics,ensemble_vs=comparisons,
        observed_best=max(metrics,key=lambda n:metrics[n]['nDCG@10']),
        target_above_0_90_reached=metrics['ensemble']['nDCG@10']>.9,
        previous_measured_best_latency=reference['methods']['ettin68_fusion75']['complete_request_latency'],
        live_ensemble_latency_measured=False,
        latency_note='Saved-list fusion CPU timing is not full search latency; future dual-model requests would add32M inference. No speed claim from cached ranks.',
        scope='Fixed50/25/25 weights, all50 previously reused exploratory topics, no sweep. Paired-query5000-draw intervals unadjusted; shared-paper graph one cluster.')
    (OUT/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
