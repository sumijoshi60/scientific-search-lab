"""Report completed checkpoints only; refuse to label a partial run full50."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from evaluation_support import read_inputs,library_metrics,LABELS,clusters,paired
from run_nemotron_single_full import ROOT,OUT,reference,check_preserved


def stats(values):
    return dict(mean_seconds=float(np.mean(values)),median_seconds=float(np.median(values)),
        p95_seconds=float(np.percentile(values,95)),max_seconds=max(values),
        requests_over_1_5=sum(v>1.5 for v in values),observations=len(values))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--partial',action='store_true')
    args = parser.parse_args()
    files = sorted((OUT/'queries').glob('*.json'),key=lambda p:int(p.stem))
    if not files:raise ValueError('No completed queries; nothing to evaluate')
    if len(files)!=50 and not args.partial:
        raise ValueError('Full50 is incomplete; use --partial for explicitly preliminary results')
    if len(files)==50 and (OUT/'comparison.json').exists():raise FileExistsError('Final comparison already saved')
    records = [json.loads(p.read_text()) for p in files]
    ids = [r['query_id'] for r in records]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate completed query')
    ref = reference()
    rankings = {'current_best':{},'nemotron_single':{}}
    for r in records:
        q=r['query_id'];a,b=r['baseline_ids'],r['ranking_ids']
        if a!=[d for d,_ in ref[q]] or max(abs(s-t) for s,(_,t) in zip(r['baseline_scores'],ref[q]))>1e-12:
            raise ValueError('Current-best control changed')
        if len(b)!=100 or len(set(b))!=100 or set(a)!=set(b) or a[20:]!=b[20:]:raise ValueError('Invalid membership/tail')
        if r['fallback'] and b!=a:raise ValueError('Fallback must retain entire original ranking')
        rankings['current_best'][q]=a;rankings['nemotron_single'][q]=b
    #Inference already wrote all completed result checkpoints before labels enter.
    queries,all_judgments,_=read_inputs()
    judgments={q:all_judgments[q] for q in ids}
    selected=[q for q in queries if q['_id'] in judgments]
    per,metrics={},{}
    for name,run in rankings.items():
        per[name],means=library_metrics(judgments,run)
        metrics[name]={label:means[key] for label,key in LABELS.items()}
    for q in ids:
        if abs(per['current_best'][q]['Recall@100']-per['nemotron_single'][q]['Recall@100'])>1e-12:raise ValueError('Recall changed')
    deltas=[per['nemotron_single'][q]['nDCG@10']-per['current_best'][q]['nDCG@10'] for q in ids]
    comparisons=dict(mean_ndcg_delta=float(np.mean(deltas)),wins=sum(v>1e-12 for v in deltas),
        ties=sum(abs(v)<=1e-12 for v in deltas),regressions=sum(v < -1e-12 for v in deltas))
    if len(ids)==50:comparisons['exploratory_paired_bootstrap']=paired(deltas,clusters(selected,judgments))
    attempts=json.loads((OUT/'attempts.json').read_text())
    successful_responses=[a for a in attempts if a['status']=='response']
    costs=[(r.get('usage') or {}).get('cost') for r in successful_responses]
    if any(c is None or c!=0 for c in costs):raise ValueError('Nonzero/missing cost')
    reliability=dict(completed_queries=len(ids),retried=sum(r['retried'] for r in records),
        fallbacks=sum(r['fallback'] for r in records),
        initial_invalid=sum(not r['validation_attempts'][0]['valid'] for r in records),
        recovered=sum(r['retried'] and not r['fallback'] for r in records),
        response_attempts=len(successful_responses),total_http_attempts=len(attempts),
        interrupted_attempts=sum(a['query_id'] not in judgments for a in attempts))
    latency=dict(current_best_paired=stats([r['baseline_request_seconds'] for r in records]),
        nemotron_complete=stats([r['complete_request_seconds'] for r in records]),
        added_llm_stage=stats([r['llm_stage_seconds'] for r in records]),
        scope='Matched actual live engine requests on completed queries, including invalid-output retry/fallback. Preparation/admin quota checks/browser excluded. Sessions may span days; paired same-request baseline retained.')
    check_preserved()
    prefix='' if len(ids)==50 else 'partial_'
    result=dict(status='complete' if len(ids)==50 else 'incomplete_waiting_for_free_quota',
        completed_queries=len(ids),target_queries=50,evaluated_query_ids=ids,
        missing_query_ids=[str(i) for i in range(1,51) if str(i) not in ids],
        metrics=metrics,comparison=comparisons,reliability=reliability,latency=latency,
        total_reported_cost=sum(costs),full50_comparison_complete=len(ids)==50,
        scope='Reused exploratory queries. Every completed query, including fallback, remains in averages. Unrun queries are not assigned fallback or zero scores. No new live app option.')
    (OUT/(prefix+'comparison.json')).write_text(json.dumps(result,indent=2)+'\n')
    (OUT/(prefix+'evaluation.json')).write_text(json.dumps(dict(per_query=per,metrics=metrics),indent=2)+'\n')
    for name,run in rankings.items():
        with (OUT/(prefix+name+'_rankings.tsv')).open('w') as stream:
            writer=csv.writer(stream,delimiter='\t');writer.writerow(['query_id','document_id','rank','order_score'])
            for q,docs in run.items():
                for rank,d in enumerate(docs,1):writer.writerow([q,d,rank,101-rank])
    payload=json.loads((ROOT/'results/ndcg_improvement/candidate_pools.json').read_text())
    order=sorted(ids,key=lambda q:per['nemotron_single'][q]['nDCG@10']-per['current_best'][q]['nDCG@10'])
    examples=[]
    for q in list(dict.fromkeys(order[-2:][::-1]+order[:2])):
        docs=list(dict.fromkeys(rankings['current_best'][q][:5]+rankings['nemotron_single'][q][:5]))
        examples.append(dict(query_id=q,query=next(t['text'] for t in selected if t['_id']==q),
            metrics={n:per[n][q] for n in per},papers=[dict(document_id=d,title=payload['papers'][d]['title'],
                judgment=judgments[q].get(d,'unjudged'),ranks={n:run[q].index(d)+1 for n,run in rankings.items()}) for d in docs]))
    (OUT/(prefix+'examples.json')).write_text(json.dumps(dict(examples=examples),indent=2)+'\n')
    lines=['# '+('Full50 evaluation' if len(ids)==50 else 'Partial evaluation — full50 not yet complete'),'',
        f"Completed and evaluated **{len(ids)}/50 queries**. Remaining queries are unrun, not fallbacks. Progress is checkpointed and the current best/Streamlit are unchanged.",'',
        'This run uses one fixed free Nemotron model after a fresh live current-best68M/BM25 pipeline. Original top20 title/abstracts, strict JSON schema, ID validation, at most one corrective retry, then original-ranking fallback. No labels enter API requests; ranks21–100 remain unchanged.','',
        '| Version | nDCG@10 | Recall@100 | MRR@10 | Mean complete request s | Median s | p95 s |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name,timing in [('current_best','current_best_paired'),('nemotron_single','nemotron_complete')]:
        m=metrics[name];t=latency[timing]
        lines.append(f"| {name} | {m['nDCG@10']:.4f} | {m['Recall@100']:.4f} | {m['MRR@10']:.4f} | {t['mean_seconds']:.3f} | {t['median_seconds']:.3f} | {t['p95_seconds']:.3f} |")
    lines+=['',f"nDCG wins/ties/regressions on the completed queries: {comparisons['wins']}/{comparisons['ties']}/{comparisons['regressions']}. Retries:{reliability['retried']}; fallbacks:{reliability['fallbacks']}; reported cost:${sum(costs):.2f}.",'',
        f"Added LLM stage mean:{latency['added_llm_stage']['mean_seconds']:.3f}s. Complete timings are paired actual elapsed measurements, not summed from old sessions. Preparation, administrative quota checks and browser rendering are excluded. Multiple free-quota sessions may have different machine/provider load, so their session IDs and dates are retained.",'',
        'Metric rules: existing ir_measures providers and independent direct arithmetic; supplied graded relevance for nDCG, positive threshold>=1 for Recall/MRR, unjudged zero credit without declaring scientific irrelevance. These queries have been reused, so results remain exploratory.','',
        ('No final all50 conclusion is available yet. These partial averages must not be compared directly with the previous all50 score0.8336.' if len(ids)!=50 else 'All50 complete; compare against the paired current-best control using the same queries.'),'',
        'Resume after free quota is available:','',
        '```sh','SciFact/.venv/bin/python TREC-COVID/run_nemotron_single_full.py --resume','```','',
        'The runner verifies existing files, skips completed query checkpoints and reserves two free calls before starting another query. It never purchases credits or selects a paid/model fallback. It stops for inspection on interrupted HTTP requests instead of silently duplicating them.','']
    (OUT/('REPORT.md' if len(ids)==50 else 'PARTIAL_REPORT.md')).write_text('\n'.join(lines))
    (OUT/(prefix+'verification.json')).write_text(json.dumps(dict(completed_queries=len(ids),
        saved_control_ids_order_scores_exact=True,original_candidate_identity_and_tail_preserved=True,
        fallback_queries_included=True,unrun_queries_excluded_and_marked_incomplete=True,
        established_library_and_direct_metrics_agree=True,existing_protected_files_unchanged=True,
        full50_complete=len(ids)==50),indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
