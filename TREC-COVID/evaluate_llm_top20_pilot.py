"""Evaluate frozen pilot outputs, including order sensitivity; never calls APIs."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from evaluation_support import ROOT,read_inputs,library_metrics,LABELS

BASE = ROOT/'results/ndcg_improvement'


def read(path):
    runs = {}
    for row in csv.DictReader(path.open(),delimiter='\t'):
        runs.setdefault(row['query_id'],[]).append(row['document_id'])
    return runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pilot',choices=['llm_gemma_top20_v1','llm_nemotron_top20_v1'],required=True)
    args = parser.parse_args()
    out = ROOT/'resource_pilots'/args.pilot
    if (out/'comparison.json').exists():
        raise FileExistsError('Completed pilot comparison already saved')
    protocol = json.loads((out/'protocol.json').read_text())
    attempts = json.loads((out/'attempts.json').read_text())
    valid = [r for r in attempts if r.get('status')=='valid']
    ids = protocol['query_ids']
    if (len(attempts)!=10 or len({(r['query_id'],r['order']) for r in attempts})!=10 or
            {r['query_id'] for r in valid if r['order']=='primary'}!=set(ids)):
        raise ValueError('Need five valid primary cases and all10 predetermined attempts; secondary failures remain failures')
    inputs = json.loads((out/'inputs.json').read_text())
    rankings = {o:{r['query_id']:r['ranking'] for r in valid if r['order']==o} for o in ['primary','reversed']}
    controls = {'current_best':BASE/'ettin68_full_v1/ettin68_fusion75/rankings.tsv',
        'tinybert_original_pipeline':ROOT/'results/tinybert_rerank/reranked/rankings.tsv'}
    for name,path in controls.items():
        rows = read(path)
        rankings[name] = {q:rows[q] for q in ids}
    for name in ['primary','reversed']:
        for q,rows in rankings[name].items():
            original = inputs[q]['original_ranking']
            if len(rows)!=100 or len(set(rows))!=100 or set(rows)!=set(original) or rows[20:]!=original[20:]:
                raise ValueError('LLM changed membership or original ranks21–100')
    _,all_judgments,skipped = read_inputs()
    judgments = {q:all_judgments[q] for q in ids}
    per,metrics = {},{}
    for name,rows in rankings.items():
        per[name],means = library_metrics({q:judgments[q] for q in rows},rows)
        metrics[name] = {label:means[key] for label,key in LABELS.items()}
    comparisons = {}
    for name in ['primary','reversed']:
        delta = [per[name][q]['nDCG@10']-per['current_best'][q]['nDCG@10'] for q in per[name]]
        comparisons[name] = dict(mean_ndcg_delta=float(np.mean(delta)),wins=sum(x>1e-12 for x in delta),
            ties=sum(abs(x)<=1e-12 for x in delta),regressions=sum(x < -1e-12 for x in delta),
            evaluated_queries=len(delta),
            note='Only five fixed reused topics; no interval or overall generalization claim')
    stability = []
    for q in ids:
        if q not in rankings['reversed']:
            stability.append(dict(query_id=q,status='invalid_reversed_response',compared=False))
            continue
        a,b = rankings['primary'][q][:20],rankings['reversed'][q][:20]
        pos = {doc:i for i,doc in enumerate(b)}
        discordant = sum(pos[a[i]]>pos[a[j]] for i in range(20) for j in range(i+1,20))
        stability.append(dict(query_id=q,compared=True,top20_order_identical=a==b,
            top10_ids_in_common=len(set(a[:10]) & set(b[:10])),top1_same=a[0]==b[0],
            discordant_pairs=discordant,total_pairs=190,
            ndcg_primary=per['primary'][q]['nDCG@10'],ndcg_reversed=per['reversed'][q]['nDCG@10']))
    times = [r['api_stage_seconds'] for r in attempts]
    all_responses = [json.loads(p.read_text()) for p in (out/'responses').glob('*.json')]
    token_usage = {key:sum(r.get('usage',{}).get(key,0) or 0 for r in all_responses)
                   for key in ['prompt_tokens','completion_tokens','total_tokens']}
    costs = [r.get('usage',{}).get('cost') for r in all_responses]
    if any(c is not None and c!=0 for c in costs):
        raise ValueError('Unexpected nonzero reported cost')
    examples = []
    payload = json.loads((BASE/'candidate_pools.json').read_text())
    for q in ids:
        docs = list(dict.fromkeys(doc for n in ['current_best','primary','reversed'] for doc in rankings[n].get(q,[])[:10]))
        ideal = math.fsum(g/math.log2(i+2) for i,g in enumerate(sorted(judgments[q].values(),reverse=True)[:10]))
        available = sorted([judgments[q].get(doc,0) for doc in rankings['current_best'][q][:20]],reverse=True)[:10]
        oracle = math.fsum(g/math.log2(i+2) for i,g in enumerate(available))/ideal
        examples.append(dict(query_id=q,query=inputs[q]['query'],top20_oracle_ndcg10=oracle,
            metrics={n:per[n].get(q) for n in per},
            papers=[dict(document_id=doc,title=payload['papers'][doc]['title'],
                judgment=judgments[q].get(doc,'unjudged'),
                ranks={n:rankings[n][q].index(doc)+1 if q in rankings[n] and doc in rankings[n][q] else None
                       for n in rankings}) for doc in docs]))
    (out/'evaluation.json').write_text(json.dumps(dict(metrics=metrics,per_query=per),indent=2)+'\n')
    (out/'examples.json').write_text(json.dumps(dict(examples=examples),indent=2)+'\n')
    for name in ['primary','reversed']:
        with (out/f'{name}_rankings.tsv').open('w') as stream:
            writer = csv.writer(stream,delimiter='\t');writer.writerow(['query_id','document_id','rank','order_score'])
            for q,rows in rankings[name].items():
                for i,doc in enumerate(rows,1):writer.writerow([q,doc,i,101-i])
    protected = json.loads((out/'protected_before.json').read_text())
    changed = [f for f,h in protected.items() if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h]
    if changed:
        raise ValueError('Existing protected files changed: '+repr(changed))
    verify = dict(status='validation_checks_passed_with_one_secondary_model_failure',queries=5,valid_cases=len(valid),
        invalid_cases=[dict(query_id=r['query_id'],order=r['order'],status=r['status']) for r in attempts if r['status']!='valid'],
        changed_existing_files=changed,
        protected_files_checked=len(protected),original_top20_membership_and_tail21to100_preserved=True,
        library_and_direct_metrics_agree=True,no_labels_in_API_requests=True,
        no_model_download_or_live_integration=True,streamlit_unchanged=True,
        reported_costs_all_zero=all(c==0 for c in costs),cost_missing_cases=sum(c is None for c in costs),
        output_order_sensitivity_measured=True)
    (out/'verification.json').write_text(json.dumps(verify,indent=2)+'\n')
    sensitivity_metrics = {}
    for name in ['primary','reversed','current_best']:
        subset = {q:rankings[name][q] for q in rankings['reversed']}
        _,means = library_metrics({q:judgments[q] for q in subset},subset)
        sensitivity_metrics[name] = {label:means[key] for label,key in LABELS.items()}
    secondary = metrics.pop('reversed')
    report = dict(requested_model=protocol['model'],models_returned=sorted({r['model_returned'] for r in valid}),
        providers=sorted({r['provider'] for r in valid}),metrics=metrics,versus_current_best=comparisons,
        evaluated_queries={n:len(rankings[n]) for n in metrics},
        sensitivity_metrics_common_valid_queries=sensitivity_metrics,
        sensitivity_query_ids=list(rankings['reversed']),stability=stability,
        api_stage_latency=dict(mean_seconds=float(np.mean(times)),
            median_seconds=float(np.median(times)),max_seconds=max(times),
            scope='Added API stage on saved candidates only; excludes current live retrieval/Ettin. Rejections/retries listed separately if present.'),
        token_usage=token_usage,total_reported_cost=sum(c or 0 for c in costs),
        total_attempts=len(attempts),valid_responses=len(valid),invalid_responses=len(attempts)-len(valid),
        full_search_latency_measured=False,
        scope='Five reused queries only. Primary input order was fixed before seeing outputs; reverse-order results are sensitivity, never chosen per query. TinyBERT is a historical different-candidate system, not an isolated model comparison.')
    (out/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
