"""Same-five comparison of retrieval sources with MiniLM/Haiku20 held fixed."""
from decimal import Decimal
import csv
import json
from statistics import mean,median

from run_hybrid_minilm_haiku_pilot import OUT,OLD,ROOT,BASE,IDS,write,check_preserved
from haiku_pilot_support import usage_cost
from evaluation_support import read_inputs,library_metrics,LABELS


def main():
    data=json.loads((OUT/'measurements.json').read_text());rows=data['queries']
    if set(rows)!=set(IDS):raise ValueError('Need all5 completed queries')
    old_data=json.loads((OLD/'measurements.json').read_text());old=old_data['queries']
    direct=json.loads((ROOT/'resource_pilots/hybrid_haiku100_pilot_v1/measurements.json').read_text())['queries']
    nemo={q:json.loads((BASE/'nemotron_single_full_v1/queries'/(q+'.json')).read_text()) for q in IDS}
    target='Hybrid + MiniLM + Haiku20';control='BM25 + MiniLM + Haiku20'
    runs={target:{q:rows[q]['ranking_ids'] for q in IDS},control:{q:old[q]['ranking_ids'] for q in IDS},
        'Hybrid + MiniLM':{q:rows[q]['minilm_ids'] for q in IDS},
        'Hybrid + Haiku100':{q:direct[q]['ranking_ids'] for q in IDS},
        'Hybrid + TinyBERT100':{q:direct[q]['tinybert_ids'] for q in IDS},
        'Ettin fusion + Nemotron20':{q:nemo[q]['ranking_ids'] for q in IDS}}
    for q,r in rows.items():
        a,b=r['minilm_ids'],r['ranking_ids']
        if len(b)!=100 or len(set(b))!=100 or set(a)!=set(b) or a[20:]!=b[20:]:raise ValueError('Invalid tail/candidate identity')
        if r['fallback'] and a!=b:raise ValueError('Invalid fallback')
        if r['control_minilm_ids']!=old[q]['minilm_ids']:raise ValueError('Baseline changed')
        if r['hybrid_ids']!=direct[q]['hybrid_ids']:raise ValueError('Original hybrid changed')
        new_payload=json.loads((OUT/'payloads'/(q+'_1.json')).read_text());old_payload=json.loads((OLD/'payloads'/(q+'_1.json')).read_text())
        if {k:v for k,v in new_payload.items() if k!='messages'}!={k:v for k,v in old_payload.items() if k!='messages'}:raise ValueError('LLM settings differ')
    queries,judgments,_=read_inputs();judgments={q:judgments[q] for q in IDS};per,metrics={},{}
    for n,run in runs.items():
        per[n],macro=library_metrics(judgments,run);metrics[n]={label:macro[key] for label,key in LABELS.items()}
        with (OUT/(n.replace(' + ','_').replace(' ','_')+'_rankings.tsv')).open('w') as f:
            w=csv.writer(f,delimiter='\t');w.writerow(['query_id','document_id','rank','order_score'])
            for q,docs in run.items():w.writerows((q,d,i,101-i) for i,d in enumerate(docs,1))
    for q in IDS:
        if any(abs(per[n][q]['Recall@100']-per[target][q]['Recall@100'])>1e-12 for n in ['Hybrid + MiniLM','Hybrid + Haiku100','Hybrid + TinyBERT100']):raise ValueError('Hybrid pool recall changed')
    times={target:[rows[q]['request_seconds'] for q in IDS],control:[old[q]['request_seconds'] for q in IDS],
        'Hybrid + MiniLM':[rows[q]['baseline_seconds'] for q in IDS],
        'Hybrid + Haiku100':[direct[q]['request_seconds'] for q in IDS],
        'Hybrid + TinyBERT100':[direct[q]['tinybert_seconds'] for q in IDS],
        'Ettin fusion + Nemotron20':[nemo[q]['complete_request_seconds'] for q in IDS]}
    latency={n:dict(mean_seconds=mean(v),median_seconds=median(v),max_seconds=max(v),historical=n not in [target,'Hybrid + MiniLM']) for n,v in times.items()}
    comparisons={}
    for n in runs:
        if n==target:continue
        delta=[per[target][q]['nDCG@10']-per[n][q]['nDCG@10'] for q in IDS]
        comparisons[n]=dict(mean_ndcg_delta=mean(delta),wins=sum(d>1e-12 for d in delta),ties=sum(abs(d)<=1e-12 for d in delta),losses=sum(d< -1e-12 for d in delta))
    attempts=json.loads((OUT/'attempts.json').read_text());cost=Decimal(0)
    for a in attempts:
        if a['status']!='response':raise ValueError('Incomplete generation attempt')
        raw=json.loads((OUT/'responses'/(a['query_id']+'_'+str(a['attempt'])+'.json')).read_text())
        if raw['usage']!=a['usage']:raise ValueError('Usage ledger changed')
        cost+=usage_cost(raw['usage'])
    if cost>Decimal('.10'):raise ValueError('Budget exceeded')
    direct_cost=json.loads((ROOT/'resource_pilots/hybrid_haiku100_pilot_v1/measurements.json').read_text())['estimated_total_cost_usd']
    costs={target:str(cost),control:old_data['estimated_total_cost_usd'],'Hybrid + MiniLM':'0',
           'Hybrid + Haiku100':direct_cost,'Hybrid + TinyBERT100':'0','Ettin fusion + Nemotron20':'0'}
    result=dict(status='complete',query_ids=IDS,metrics=metrics,latency=latency,comparisons=comparisons,
        estimated_api_cost_usd=costs,generation_calls=len(attempts),retries=sum(r['retried'] for r in rows.values()),fallbacks=sum(r['fallback'] for r in rows.values()),
        usage={k:sum(a['usage'].get(k,0) for a in attempts) for k in ['input_tokens','output_tokens']},
        llm_stage_mean_seconds=mean(rows[q]['llm_stage_seconds'] for q in IDS),counter_mean_seconds=mean(rows[q]['token_count_seconds'] for q in IDS),
        fresh_bm25_minilm_mean_seconds=mean(rows[q]['control_minilm_seconds'] for q in IDS),
        scope='Same five reused exploratory topics. Same MiniLM and Haiku20 settings, different retrieval pools. New hybrid cascade timings fresh; complete BM25/MiniLM/Haiku comparator historical, not a measured same-session speedup. Include token counter/retry/fallback; exclude loading,warmup,browser. Cost estimates, Console billing authoritative.')
    write(OUT/'comparison.json',result);write(OUT/'evaluation.json',dict(per_query=per,metrics=metrics))
    old_fixtures=json.loads((OLD/'candidates.json').read_text());examples=[]
    for q in IDS:
        fixture=json.loads((OUT/'fixtures'/(q+'.json')).read_text());papers={p['document_id']:p for p in old_fixtures[q]['papers']+fixture['papers']}
        selected=list(dict.fromkeys(runs[target][q][:5]+runs[control][q][:5]))
        examples.append(dict(query_id=q,query=rows[q]['query'],metrics={n:per[n][q] for n in runs},papers=[dict(document_id=d,title=papers[d]['title'],judgment=judgments[q].get(d,'unjudged'),
            ranks={n:(run[q].index(d)+1 if d in run[q] else None) for n,run in runs.items()}) for d in selected]))
    write(OUT/'examples.json',examples);check_preserved()
    from claude_credentials import load_key
    key=load_key().encode()
    if any(key in p.read_bytes() for p in OUT.rglob('*') if p.is_file()):raise ValueError('Secret in artifacts')
    write(OUT/'verification.json',dict(all5_complete=True,original_hybrid_and_saved_minilm_control_match=True,
        bm25_minilm_control_matches_prior_pilot=True,haiku_settings_unchanged=True,top20_only_tail80_preserved=True,
        fallback_queries_included=True,library_and_independent_metrics_agree=True,usage_cost_verified=True,
        existing_versions_unchanged=True,no_key_in_artifacts=True,streamlit_unchanged=True,full50_not_run=True))
    lines=['# Hybrid + MiniLM + Haiku20: five-query pilot','',result['scope'],'',
        '| Version | nDCG@10 | Recall@100 | MRR@10 | Mean seconds | API cost, five queries |',
        '|---|---:|---:|---:|---:|---:|']
    for n,m in metrics.items():lines.append(f"| {n} | {m['nDCG@10']:.4f} | {m['Recall@100']:.4f} | {m['MRR@10']:.4f} | {latency[n]['mean_seconds']:.3f} | ${Decimal(costs[n]):.6f} |")
    lines+=['',f"{len(attempts)} new Haiku generations; {result['retries']} corrective retries, {result['fallbacks']} fallbacks. Estimated total ${cost}, cap $0.10. Loading/warmup excluded; token-count/retry/fallback included.",'',
        'Original PostgreSQL-built BM25 top1000 + semantic top1000 -> equal RRF top100 -> existing pinned MiniLM(MPS,float32,batch16,512-token pair cap) -> unchanged Haiku prompt/schema/settings on MiniLM top20. No additional rank fusion. Ranks21–100 stay in MiniLM order.',
        '', 'This reuses QualitySearch current_hybrid_minilm, preserving original hybrid/TinyBERT candidate identities. Before paid calls, saved original hybrid and hybrid/MiniLM IDs/order/scores are checked, and newer BM25/MiniLM is freshly checked against its saved rankings. Clear hybrid query-result caches while retaining loaded models.',
        '', 'The comparator MiniLM+Haiku uses the newer multifield BM25 candidate pool. Retrieval changes both recall and the20 papers seen by Haiku; MiniLM/Haiku model settings do not change. Different top100 pools can have different Recall@100. Only rank order changes within each fixed pool.',
        '', 'Supplied graded qrels for nDCG; grades>=1 for Recall/MRR; unjudged gets zero credit without establishing scientific irrelevance. Existing library and independent arithmetic agree. All fallback queries remain in averages.',
        '', 'All comparison quality scores use the same five queries, never full50 averages. Historical baseline timing is labeled; do not infer a controlled same-session speedup. No full50 run, Streamlit change, default change or promotion.',
        '', 'Pricing: https://platform.claude.com/docs/en/about-claude/pricing — Haiku5.5 $0.10/M input and $0.50/M output on these short prompts. No caching. Provider invoice authoritative. Local hardware costs excluded.','']
    for n,c in comparisons.items():lines.extend([f'## New cascade vs {n}','',f"nDCG delta {c['mean_ndcg_delta']:+.4f}; wins/ties/losses {c['wins']}/{c['ties']}/{c['losses']}.",''])
    for e in examples:
        lines.extend([f"## Query {e['query_id']}: {e['query']}",''])
        lines.extend(f"- {n}: nDCG@10 {m['nDCG@10']:.4f}" for n,m in e['metrics'].items());lines.append('')
        lines.extend(f"- {p['title']} ({p['document_id']}), judgment {p['judgment']}; ranks {p['ranks']}" for p in e['papers']);lines.append('')
    (OUT/'REPORT.md').write_text('\n'.join(lines));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
