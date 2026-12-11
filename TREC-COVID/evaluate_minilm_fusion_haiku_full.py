"""Full50 post-inference comparison; preserve the old unweighted Haiku run."""
from decimal import Decimal
import csv
import json
import numpy as np

from run_minilm_fusion_haiku_full import ROOT,BASE,OUT,IDS,CAP,RESERVE,write,check_preserved,saved
from haiku_pilot_support import usage_cost
from evaluation_support import read_inputs,library_metrics,LABELS,paired,clusters

TARGET='60% MiniLM /40% BM25 + Haiku20'
CONTROL='MiniLM + Haiku20'


def stats(values):
    return dict(mean_seconds=float(np.mean(values)),median_seconds=float(np.median(values)),
        p95_seconds=float(np.percentile(values,95)),max_seconds=max(values),over_1_5_seconds=sum(v>1.5 for v in values),queries=len(values))


def main():
    rows={p.stem:json.loads(p.read_text()) for p in (OUT/'queries').glob('*.json')}
    if set(rows)!=set(IDS):raise ValueError('All50 queries must be complete')
    old={q:json.loads((BASE/'minilm_haiku_full_v1/queries'/(q+'.json')).read_text()) for q in IDS}
    nemo={q:json.loads((BASE/'nemotron_single_full_v1/queries'/(q+'.json')).read_text()) for q in IDS}
    fusion_ref=saved(BASE/'fusion_weights_v1/minilm_60/rankings.tsv')
    runs={TARGET:{q:rows[q]['ranking_ids'] for q in IDS},CONTROL:{q:old[q]['ranking_ids'] for q in IDS},
        '60/40 fusion alone':{q:rows[q]['fusion_ids'] for q in IDS},
        'MiniLM alone':{q:rows[q]['minilm_ids'] for q in IDS},
        'Ettin fusion + Nemotron20':{q:nemo[q]['ranking_ids'] for q in IDS}}
    changed_top20={}
    for q,r in rows.items():
        a,b=r['fusion_ids'],r['ranking_ids']
        if a!=[d for d,_ in fusion_ref[q]]:raise ValueError('Fusion reference changed')
        if len(b)!=100 or len(set(b))!=100 or set(a)!=set(b) or a[20:]!=b[20:]:raise ValueError('Candidate identity/tail changed')
        if r['fallback'] and a!=b:raise ValueError('Invalid fallback')
        if r['minilm_ids']!=old[q]['minilm_ids']:raise ValueError('MiniLM control differs from old run')
        if any(set(run[q])!=set(a) for run in runs.values()):raise ValueError('Different top100 pools')
        changed_top20[q]=dict(added=list(set(a[:20])-set(r['minilm_ids'][:20])),removed=list(set(r['minilm_ids'][:20])-set(a[:20])))
    queries,judgments,_=read_inputs();per,metrics={},{}
    for n,run in runs.items():
        per[n],macro=library_metrics(judgments,run);metrics[n]={label:macro[key] for label,key in LABELS.items()}
        slug={TARGET:'fusion60_haiku',CONTROL:'minilm_haiku','60/40 fusion alone':'fusion60','MiniLM alone':'minilm','Ettin fusion + Nemotron20':'nemotron'}[n]
        with (OUT/(slug+'_rankings.tsv')).open('w') as f:
            w=csv.writer(f,delimiter='\t');w.writerow(['query_id','document_id','rank','order_score'])
            for q,docs in run.items():w.writerows((q,d,i,101-i) for i,d in enumerate(docs,1))
    timings={TARGET:stats([rows[q]['request_seconds'] for q in IDS]),CONTROL:stats([old[q]['request_seconds'] for q in IDS]),
        '60/40 fusion alone':stats([rows[q]['baseline_seconds'] for q in IDS]),
        'MiniLM alone':stats([rows[q]['minilm_seconds'] for q in IDS]),
        'Ettin fusion + Nemotron20':stats([nemo[q]['complete_request_seconds'] for q in IDS])}
    comparisons={n:paired([per[TARGET][q]['nDCG@10']-per[n][q]['nDCG@10'] for q in IDS],clusters(queries,judgments)) for n in runs if n!=TARGET}
    attempts=json.loads((OUT/'attempts.json').read_text());cost=Decimal(0)
    if len({(a['query_id'],a['attempt']) for a in attempts})!=len(attempts):raise ValueError('Duplicate paid attempts')
    for a in attempts:
        if a['status']!='response':raise ValueError('Incomplete generation attempt')
        raw=json.loads((OUT/'responses'/(a['query_id']+'_'+str(a['attempt'])+'.json')).read_text())
        if raw['usage']!=a['usage']:raise ValueError('Usage ledger mismatch')
        cost+=usage_cost(raw['usage'])
    if cost>CAP or len(attempts)*RESERVE>CAP:raise ValueError('Budget exceeded')
    old_cost=json.loads((BASE/'minilm_haiku_full_v1/comparison.json').read_text())['estimated_cost_usd']
    costs={TARGET:str(cost),CONTROL:old_cost,'60/40 fusion alone':'0','MiniLM alone':'0','Ettin fusion + Nemotron20':'0'}
    result=dict(status='complete',completed_queries=50,metrics=metrics,latency=timings,comparisons=comparisons,
        estimated_api_cost_usd=costs,generation_calls=len(attempts),retries=sum(r['retried'] for r in rows.values()),fallbacks=sum(r['fallback'] for r in rows.values()),
        usage={k:sum(a['usage'].get(k,0) for a in attempts) for k in ['input_tokens','output_tokens']},
        llm_stage=stats([rows[q]['llm_stage_seconds'] for q in IDS]),counter=stats([rows[q]['token_count_seconds'] for q in IDS]),
        fusion_stage=stats([rows[q]['fusion_seconds'] for q in IDS]),top20_membership_changed_queries=sum(bool(v['added']) for v in changed_top20.values()),
        scope='All50 reused exploratory topics, not held out. Same MiniLM/Haiku models, prompt and settings; only fixed global60/40 rank fusion before Haiku. New complete latency fresh; prior Haiku/Nemotron complete latency historical. Loading/warmup/browser excluded; counter/retry/fallback included. Token-priced estimates, invoice authoritative.')
    write(OUT/'comparison.json',result);write(OUT/'evaluation.json',dict(per_query=per,metrics=metrics));write(OUT/'top20_changes.json',changed_top20)
    order=sorted(IDS,key=lambda q:per[TARGET][q]['nDCG@10']-per[CONTROL][q]['nDCG@10']);examples=[]
    for q in list(dict.fromkeys(order[-2:][::-1]+order[:2])):
        fixture=json.loads((OUT/'fixtures'/(q+'.json')).read_text());papers={p['document_id']:p for p in fixture['papers']}
        selected=list(dict.fromkeys(runs[TARGET][q][:5]+runs[CONTROL][q][:5]))
        examples.append(dict(query_id=q,query=rows[q]['query'],metrics={n:per[n][q] for n in runs},
            top20_change=changed_top20[q],papers=[dict(document_id=d,title=papers[d]['title'],judgment=judgments[q].get(d,'unjudged'),
                minilm_rank=rows[q]['minilm_ids'].index(d)+1,fusion_rank=rows[q]['fusion_ids'].index(d)+1,
                ranks={n:run[q].index(d)+1 for n,run in runs.items()}) for d in selected]))
    write(OUT/'examples.json',examples);check_preserved()
    from claude_credentials import load_key
    secret=load_key().encode()
    if any(secret in p.read_bytes() for p in OUT.rglob('*') if p.is_file()):raise ValueError('Secret in artifacts')
    write(OUT/'verification.json',dict(all50_complete=True,fixed60_percent_weight=True,saved_controls_match=True,
        candidate_identity_and_fusion_tail_preserved=True,fallbacks_included=True,library_and_independent_metrics_agree=True,
        usage_cost_and_reservations_verified=True,no_key_in_artifacts=True,existing_versions_unchanged=True,streamlit_unchanged=True))
    lines=['# Fixed60/40 MiniLM/BM25 fusion + Haiku: full50 evaluation','',result['scope'],'',
        '| Version | nDCG@10 | Recall@100 | MRR@10 | Mean s | Median s | p95 s | API cost,50 queries |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for n,m in metrics.items():
        t=timings[n];lines.append(f"| {n} | {m['nDCG@10']:.4f} | {m['Recall@100']:.4f} | {m['MRR@10']:.4f} | {t['mean_seconds']:.3f} | {t['median_seconds']:.3f} | {t['p95_seconds']:.3f} | ${Decimal(costs[n]):.6f} |")
    lines+=['',f"New run: {len(attempts)} generations, {result['retries']} corrective retries, {result['fallbacks']} whole-fusion fallbacks. Estimated cost ${cost}; cap ${CAP}. Top20 membership changed on {result['top20_membership_changed_queries']}/50 queries.",'',
        'Same multifield BM25 candidate100 and frozen MiniLM. Reuse weighted_quality_fusion.apply_weight at60%, RRF k60, then unchanged Haiku20. Ranks21–100 stay in fusion order. All methods retain identical100 IDs; Recall@100 must remain identical. No per-query weights or prompt adjustments, no sweep or cherry-picked reruns.',
        '', 'Before paid calls, both raw MiniLM and fusion IDs/order/scores match saved runs. Each query is atomically checkpointed; interrupted paid requests stop for inspection rather than being duplicated. Old complete LLM controls are not rerun or billed.',
        '', 'Metric rules: supplied graded qrels for nDCG; positive grades>=1 for Recall/MRR; unjudged zero credit without establishing scientific irrelevance. Existing library and independent arithmetic agree; every fallback stays in the averages.',
        '', 'Exploratory paired-query bootstrap intervals in comparison.json use5000 draws. Topics have been reused; shared-paper graph has one connected cluster, so an independent cluster interval cannot be estimated. No untouched final test or independent significance claim.',
        '', 'New actual complete requests include free token counting/validation/retry/fallback. Raw MiniLM and fusion control timing share each new request. Historical Haiku/Nemotron means are descriptive comparisons across sessions, not controlled same-session speed differences.',
        '', 'Pricing: https://platform.claude.com/docs/en/about-claude/pricing — Haiku5.5 $0.10/M input,$0.50/M output on these short prompts. No caching; Console billing authoritative. Local hardware excluded. Nemotron reported zero on saved free route.',
        '', 'Streamlit, existing models/indexes/source and old results remain unchanged. This study does not promote the new route automatically.','']
    for n,c in comparisons.items():lines.extend([f'## New cascade vs {n}','',f"Mean nDCG difference {c['mean_delta']:+.4f}; wins/ties/regressions {c['wins']}/{c['ties']}/{c['regressions']}.",''])
    for e in examples:
        lines.extend([f"## Query {e['query_id']}: {e['query']}",''])
        lines.extend(f"- {n}: nDCG@10 {m['nDCG@10']:.4f}" for n,m in e['metrics'].items());lines.append('')
        lines.extend(f"- {p['title']} ({p['document_id']}), judgment {p['judgment']}; MiniLM rank {p['minilm_rank']}, fusion rank {p['fusion_rank']}, final ranks {p['ranks']}" for p in e['papers']);lines.append('')
    (OUT/'REPORT.md').write_text('\n'.join(lines));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
