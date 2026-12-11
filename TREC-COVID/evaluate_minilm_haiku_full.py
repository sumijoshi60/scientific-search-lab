"""Evaluate all50 checkpointed queries; refuse partial full-study conclusions."""
from decimal import Decimal
import csv
import json
from pathlib import Path
import numpy as np

from run_minilm_haiku_full import ROOT, OUT, BASE, PILOT, IDS, CAP, write, check_preserved, saved
from evaluation_support import read_inputs, library_metrics, LABELS, paired, clusters


def stats(values):
    return dict(mean_seconds=float(np.mean(values)),median_seconds=float(np.median(values)),
        p95_seconds=float(np.percentile(values,95)),max_seconds=max(values),
        over_1_5_seconds=sum(v>1.5 for v in values),observations=len(values))


def main():
    records={p.stem:json.loads(p.read_text()) for p in (OUT/'queries').glob('*.json')}
    controls={p.stem:json.loads(p.read_text()) for p in (OUT/'controls').glob('*.json')}
    if set(records)!=set(IDS) or set(controls)!=set(IDS):raise ValueError('Need all50 completed requests and controls')
    old={q:json.loads((BASE/'nemotron_single_full_v1/queries'/(q+'.json')).read_text()) for q in IDS}
    refs=saved(BASE/'minilm_new_lexical100_mps/rankings.tsv')
    runs={'MiniLM':{q:records[q]['minilm_ids'] for q in IDS},
        'MiniLM + Haiku':{q:records[q]['ranking_ids'] for q in IDS},
        'Ettin-68M / BM25':{q:controls[q]['ranking_ids'] for q in IDS},
        'Ettin fusion + Nemotron':{q:old[q]['ranking_ids'] for q in IDS}}
    for q,r in records.items():
        a,b=r['minilm_ids'],r['ranking_ids']
        if a!=[d for d,_ in refs[q]]:raise ValueError('Saved MiniLM order changed')
        if max(abs(s-t) for s,(_,t) in zip(r['minilm_scores'],refs[q]))>1e-5:raise ValueError('Saved MiniLM scores changed')
        if len(b)!=100 or len(set(b))!=100 or set(a)!=set(b) or a[20:]!=b[20:]:raise ValueError('Invalid candidate identity/tail')
        if r['fallback'] and b!=a:raise ValueError('Fallback altered original ranking')
        if any(set(run[q])!=set(a) for run in runs.values()):raise ValueError('Comparators have different candidate pool')
    #The inference runner has finished before supplied labels enter evaluation.
    queries,judgments,_=read_inputs();per,metrics={},{}
    for name,run in runs.items():
        per[name],macro=library_metrics(judgments,run)
        metrics[name]={label:macro[key] for label,key in LABELS.items()}
        with (OUT/(name.replace(' / ','_').replace(' + ','_').replace(' ','_')+'_rankings.tsv')).open('w') as stream:
            writer=csv.writer(stream,delimiter='\t');writer.writerow(['query_id','document_id','rank','order_score'])
            for q in IDS:writer.writerows((q,d,i,101-i) for i,d in enumerate(run[q],1))
    timing={'MiniLM':stats([records[q]['baseline_seconds'] for q in IDS]),
            'MiniLM + Haiku':stats([records[q]['request_seconds'] for q in IDS]),
            'Ettin-68M / BM25':stats([controls[q]['request_seconds'] for q in IDS]),
            'Ettin fusion + Nemotron':stats([old[q]['complete_request_seconds'] for q in IDS])}
    comparisons={name:paired([per['MiniLM + Haiku'][q]['nDCG@10']-per[name][q]['nDCG@10'] for q in IDS],clusters(queries,judgments))
                 for name in runs if name!='MiniLM + Haiku'}
    attempts=json.loads((OUT/'attempts.json').read_text());pilot_attempts=json.loads((PILOT/'attempts.json').read_text())
    if any(a['status']!='response' for a in attempts+pilot_attempts):raise ValueError('Incomplete API attempts need inspection')
    if len({(a['query_id'],a['attempt']) for a in attempts+pilot_attempts})!=len(attempts+pilot_attempts):raise ValueError('Repeated paid attempt')
    responses=[]
    for folder,ledger in [(OUT,attempts),(PILOT,pilot_attempts)]:
        for a in ledger:
            raw=json.loads((folder/'responses'/(a['query_id']+'_'+str(a['attempt'])+'.json')).read_text())
            if raw['usage']!=a['usage']:raise ValueError('Usage ledger differs from raw response')
            responses.append(raw)
    from haiku_pilot_support import usage_cost
    cost=sum((usage_cost(r['usage']) for r in responses),Decimal(0))
    new_cost=sum((usage_cost(r['usage']) for r in responses[:len(attempts)]),Decimal(0))
    reserved=Decimal(json.loads((PILOT/'measurements.json').read_text())['estimated_total_cost_usd'])+sum((Decimal(a['maximum_reserved_usd']) for a in attempts),Decimal(0))
    if cost>CAP or reserved>CAP:raise ValueError('Budget verification failed')
    usage={k:sum(r['usage'].get(k,0) for r in responses) for k in ['input_tokens','output_tokens']}
    result=dict(status='complete',completed_queries=50,pilot_queries_reused=5,new_queries=45,
        metrics=metrics,latency=timing,comparisons=comparisons,
        generation_calls=dict(total=len(responses),new=len(attempts),reused_pilot=len(pilot_attempts)),
        retries=sum(records[q]['retried'] for q in IDS),fallbacks=sum(records[q]['fallback'] for q in IDS),
        estimated_cost_usd=str(cost),new_estimated_cost_usd=str(new_cost),usage=usage,
        application_cap_usd=str(CAP),conservative_reserved_usd=str(reserved),
        haiku_stage=stats([records[q]['haiku_stage_seconds'] for q in IDS]),
        token_counter=stats([records[q]['token_count_seconds'] for q in IDS]),
        scope='All50 reused exploratory topics, not held-out. MiniLM/Haiku timing combines pilot5 and new45 actual elapsed requests including free token counting and retry/fallback. Ettin/BM25 freshly timed50; Nemotron timing historical across quota sessions. Loading, warmup and browser excluded. Different cascades, not isolated LLM comparison. Token-priced estimates, Console billing authoritative.')
    write(OUT/'comparison.json',result);write(OUT/'evaluation.json',dict(per_query=per,metrics=metrics))
    #Select examples by fixed post-hoc largest improvements/regressions, never tune or rerun.
    order=sorted(IDS,key=lambda q:per['MiniLM + Haiku'][q]['nDCG@10']-per['Ettin fusion + Nemotron'][q]['nDCG@10'])
    pilot_fixture=json.loads((PILOT/'candidates.json').read_text());examples=[]
    for q in list(dict.fromkeys(order[-2:][::-1]+order[:2])):
        fixture=pilot_fixture[q] if q in pilot_fixture else json.loads((OUT/'fixtures'/(q+'.json')).read_text())
        docs={p['document_id']:p for p in fixture['papers']}
        selected=list(dict.fromkeys(runs['MiniLM + Haiku'][q][:5]+runs['Ettin fusion + Nemotron'][q][:5]))
        examples.append(dict(query_id=q,query=records[q]['query'],metrics={n:per[n][q] for n in runs},
            papers=[dict(document_id=d,title=docs[d]['title'],judgment=judgments[q].get(d,'unjudged'),
                         ranks={n:run[q].index(d)+1 for n,run in runs.items()}) for d in selected]))
    write(OUT/'examples.json',examples)
    check_preserved()
    from claude_credentials import load_key
    secret=load_key().encode()
    if any(secret in p.read_bytes() for p in OUT.rglob('*') if p.is_file()):raise ValueError('Secret detected in artifact')
    write(OUT/'verification.json',dict(all50_complete=True,existing_versions_unchanged=True,
        pilot5_unchanged_and_not_recalled=True,saved_minilm_control_ids_order_scores_match=True,
        current_best_controls_match=True,candidate_identity_and_tail_preserved=True,
        fallback_queries_included=True,established_library_and_independent_arithmetic_agree=True,
        ledger_matches_raw_usage=True,cost_under_cap=True,no_key_in_artifacts=True,streamlit_unchanged=True))
    lines=['# Full50 MiniLM + Haiku evaluation','',result['scope'],'',
        '| Version | nDCG@10 | Recall@100 | MRR@10 | Mean s | Median s | p95 s |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name,m in metrics.items():
        t=timing[name];lines.append(f"| {name} | {m['nDCG@10']:.4f} | {m['Recall@100']:.4f} | {m['MRR@10']:.4f} | {t['mean_seconds']:.3f} | {t['median_seconds']:.3f} | {t['p95_seconds']:.3f} |")
    lines+=['',f"Total estimated Haiku cost **${cost}**; new45 **${new_cost}**. Usage: {usage['input_tokens']} input and {usage['output_tokens']} output tokens. {len(responses)} generation calls ({len(attempts)} new, {len(pilot_attempts)} reused), {result['retries']} corrective retries, {result['fallbacks']} fallbacks. Cap ${CAP}.",'',
        f"Mean added Haiku stage {result['haiku_stage']['mean_seconds']:.3f}s, including free counter {result['token_counter']['mean_seconds']:.3f}s. All request timing excludes model preparation, warmup and browser rendering.",'',
        'All100 candidate sets are identical across these cascades. Haiku only reorders the MiniLM top20; ranks21–100 remain fixed, so Recall@100 cannot improve. A relevant paper outside the top20 cannot be rescued by Haiku in this experiment.',
        '', 'Metric rules: supplied graded qrels for nDCG, positive relevance >=1 for Recall/MRR; unjudged papers receive zero credit without declaring scientific irrelevance. Existing ir_measures providers and independent arithmetic agree. Every fallback remains included.',
        '', 'Paired query deltas and exploratory bootstrap intervals are in comparison.json. Reused topics and post-hoc example selection prevent treating these as untouched final-test results.',
        '', 'Existing versions, indexes, Streamlit and defaults are unchanged. No API calls were repeated for the five pilot topics. No stronger model, credit purchase or live promotion was performed.',
        '', 'Official pricing: https://platform.claude.com/docs/en/about-claude/pricing — Haiku5.5 input $0.10/M and output $0.50/M for these short prompts. No caching requested. Console billing is authoritative.','']
    for name,d in comparisons.items():
        lines.extend([f"## Haiku cascade vs {name}",'',f"Mean nDCG difference {d['mean_delta']:+.4f}; wins/ties/regressions {d['wins']}/{d['ties']}/{d['regressions']}.",''])
    for e in examples:
        lines.extend([f"## Query {e['query_id']}: {e['query']}",''])
        lines.extend(f"- {n}: nDCG@10 {m['nDCG@10']:.4f}" for n,m in e['metrics'].items());lines.append('')
        lines.extend(f"- {p['title']} ({p['document_id']}), judgment {p['judgment']}; ranks {p['ranks']}" for p in e['papers']);lines.append('')
    (OUT/'REPORT.md').write_text('\n'.join(lines))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
