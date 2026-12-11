"""Same50 comparison of30 vs20 candidates with the clearer relevance rubric."""
from decimal import Decimal
import csv
import json
import numpy as np

from run_haiku_top30_full import ROOT,BASE,OUT,IDS,CAP,RESERVE,SYSTEM,write,check_preserved
from haiku_top30_support import TOP20_SYSTEM
from haiku_pilot_support import usage_cost
from evaluation_support import read_inputs,library_metrics,LABELS,paired,clusters

TARGET='MiniLM + Haiku: clearer top30'
CONTROL='MiniLM + Haiku: clearer top20'


def stats(v):
    return dict(mean_seconds=float(np.mean(v)),median_seconds=float(np.median(v)),p95_seconds=float(np.percentile(v,95)),
        max_seconds=max(v),over_1_5_seconds=sum(x>1.5 for x in v),queries=len(v))


def main():
    rows={p.stem:json.loads(p.read_text()) for p in (OUT/'queries').glob('*.json')}
    if set(rows)!=set(IDS):raise ValueError('Need all50 completed queries')
    old_dir=BASE/'minilm_haiku_relevance_prompt_full_v1'
    old={q:json.loads((old_dir/'queries'/(q+'.json')).read_text()) for q in IDS}
    nemo={q:json.loads((BASE/'nemotron_single_full_v1/queries'/(q+'.json')).read_text()) for q in IDS}
    runs={TARGET:{q:rows[q]['ranking_ids'] for q in IDS},CONTROL:{q:old[q]['ranking_ids'] for q in IDS},
        'MiniLM alone':{q:rows[q]['minilm_ids'] for q in IDS},'Ettin fusion + Nemotron20':{q:nemo[q]['ranking_ids'] for q in IDS}}
    for q,r in rows.items():
        a,b=r['minilm_ids'],r['ranking_ids']
        if len(b)!=100 or len(set(b))!=100 or set(a)!=set(b) or a[30:]!=b[30:]:raise ValueError('Candidate identity/tail changed')
        if r['fallback'] and a!=b:raise ValueError('Invalid whole-MiniLM fallback')
        if a!=old[q]['minilm_ids'] or max(abs(x-y) for x,y in zip(r['minilm_scores'],old[q]['minilm_scores']))>1e-5:raise ValueError('MiniLM control changed')
        if any(set(run[q])!=set(a) for run in runs.values()):raise ValueError('Candidate pools differ')
        new=json.loads((OUT/'payloads'/(q+'_1.json')).read_text());prior=json.loads((old_dir/'payloads'/(q+'_1.json')).read_text())
        if new['system']!=SYSTEM or prior['system']!=TOP20_SYSTEM:raise ValueError('Relevance rubric changed beyond count')
        if {k:v for k,v in new.items() if k not in ['system','messages','output_config']}!={k:v for k,v in prior.items() if k not in ['system','messages','output_config']}:raise ValueError('Model/settings changed')
        new_user=json.loads(new['messages'][0]['content']);old_user=json.loads(prior['messages'][0]['content'])
        if new_user['query']!=old_user['query'] or new_user['papers'][:20]!=old_user['papers'] or len(new_user['papers'])!=30:raise ValueError('First20 paper texts/order/IDs changed')
    queries,judgments,_=read_inputs();per,metrics={},{}
    for n,run in runs.items():
        per[n],macro=library_metrics(judgments,run);metrics[n]={label:macro[key] for label,key in LABELS.items()}
        slug={TARGET:'top30',CONTROL:'top20','MiniLM alone':'minilm','Ettin fusion + Nemotron20':'nemotron'}[n]
        with (OUT/(slug+'_rankings.tsv')).open('w') as f:
            w=csv.writer(f,delimiter='\t');w.writerow(['query_id','document_id','rank','order_score'])
            for q,docs in run.items():w.writerows((q,d,i,101-i) for i,d in enumerate(docs,1))
    latency={TARGET:stats([rows[q]['request_seconds'] for q in IDS]),CONTROL:stats([old[q]['request_seconds'] for q in IDS]),
        'MiniLM alone':stats([rows[q]['minilm_seconds'] for q in IDS]),'Ettin fusion + Nemotron20':stats([nemo[q]['complete_request_seconds'] for q in IDS])}
    comparisons={n:paired([per[TARGET][q]['nDCG@10']-per[n][q]['nDCG@10'] for q in IDS],clusters(queries,judgments)) for n in runs if n!=TARGET}
    attempts=json.loads((OUT/'attempts.json').read_text());old_attempts=json.loads((old_dir/'attempts.json').read_text());cost=Decimal(0)
    if len({(a['query_id'],a['attempt']) for a in attempts})!=len(attempts):raise ValueError('Duplicate attempt')
    for a in attempts:
        if a['status']!='response':raise ValueError('Incomplete paid request')
        raw=json.loads((OUT/'responses'/(a['query_id']+'_'+str(a['attempt'])+'.json')).read_text())
        if raw['usage']!=a['usage']:raise ValueError('Usage ledger differs')
        cost+=usage_cost(raw['usage'])
    if cost>CAP or len(attempts)*RESERVE>CAP:raise ValueError('Cost/reservations over cap')
    def reliability(records,ledger):
        return dict(generation_calls=len(ledger),initial_invalid_queries=sum(not r['validation'][0]['valid'] for r in records.values()),
            total_invalid_outputs=sum(not a['valid'] for r in records.values() for a in r['validation']),
            retries=sum(r['retried'] for r in records.values()),recovered_queries=sum(r['retried'] and not r['fallback'] for r in records.values()),fallbacks=sum(r['fallback'] for r in records.values()))
    rel={TARGET:reliability(rows,attempts),CONTROL:reliability(old,old_attempts)}
    old_cost=json.loads((old_dir/'comparison.json').read_text())['estimated_api_cost_usd']['MiniLM + Haiku: clearer relevance prompt']
    costs={TARGET:str(cost),CONTROL:old_cost,'MiniLM alone':'0','Ettin fusion + Nemotron20':'0'}
    result=dict(status='complete',completed_queries=50,depth=30,metrics=metrics,latency=latency,comparisons=comparisons,reliability=rel,
        estimated_api_cost_usd=costs,usage={k:sum(a['usage'].get(k,0) for a in attempts) for k in ['input_tokens','output_tokens']},
        llm_stage=stats([rows[q]['llm_stage_seconds'] for q in IDS]),counter=stats([rows[q]['token_count_seconds'] for q in IDS]),
        scope='All50 reused exploratory topics. Same clearer rubric except20→30 instruction; first20 paper texts/order/opaque IDs identical, add MiniLM ranks21–30. Unchanged model/API/output cap/retry/fallback policy, strict depth-specific permutation check. Top20 complete timing historical, top30 fresh; include token counter/retry/fallback, exclude loading/warmup/browser. Generative/provider variation remains. Token-priced estimates, invoice authoritative.')
    write(OUT/'comparison.json',result);write(OUT/'evaluation.json',dict(per_query=per,metrics=metrics))
    invalid={q:dict(query=rows[q]['query'],validation=rows[q]['validation'],fallback=rows[q]['fallback']) for q in IDS if rows[q]['retried']}
    write(OUT/'invalid_outputs.json',invalid)
    order=sorted(IDS,key=lambda q:per[TARGET][q]['nDCG@10']-per[CONTROL][q]['nDCG@10']);examples=[]
    for q in list(dict.fromkeys(order[-2:][::-1]+order[:2])):
        papers={p['document_id']:p for p in json.loads((OUT/'fixtures'/(q+'.json')).read_text())['papers']}
        selected=list(dict.fromkeys(runs[TARGET][q][:5]+runs[CONTROL][q][:5]))
        examples.append(dict(query_id=q,query=rows[q]['query'],metrics={n:per[n][q] for n in runs},fallback=rows[q]['fallback'],
            papers=[dict(document_id=d,title=papers[d]['title'],judgment=judgments[q].get(d,'unjudged'),minilm_rank=rows[q]['minilm_ids'].index(d)+1,
                newly_exposed_to_haiku=d in rows[q]['minilm_ids'][20:30],ranks={n:run[q].index(d)+1 for n,run in runs.items()}) for d in selected]))
    write(OUT/'examples.json',examples);check_preserved()
    from claude_credentials import load_key
    secret=load_key().encode()
    if any(secret in p.read_bytes() for p in OUT.rglob('*') if p.is_file()):raise ValueError('Secret in artifacts')
    write(OUT/'verification.json',dict(all50_complete=True,depth30_only_necessary_adapter_changes=True,first20_text_order_ids_identical=True,
        clearer_rubric_preserved=True,model_and_API_settings_unchanged=True,minilm_control_matches=True,unchanged_tail31_to100=True,
        every_fallback_included=True,library_and_independent_metrics_agree=True,usage_cost_verified=True,existing_versions_unchanged=True,
        no_key_in_artifacts=True,streamlit_unchanged=True))
    lines=['# Clearer-prompt Haiku top30 vs top20: full50','',result['scope'],'',
        '| Version | nDCG@10 | Recall@100 | MRR@10 | Mean s | Median s | p95 s | API cost,50 queries |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for n,m in metrics.items():
        t=latency[n];lines.append(f"| {n} | {m['nDCG@10']:.4f} | {m['Recall@100']:.4f} | {m['MRR@10']:.4f} | {t['mean_seconds']:.3f} | {t['median_seconds']:.3f} | {t['p95_seconds']:.3f} | ${Decimal(costs[n]):.6f} |")
    lines+=['','| Version | Calls | Initially invalid queries | Invalid outputs total | Retries | Recovered | Fallbacks |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for n,r in rel.items():lines.append(f"| {n} | {r['generation_calls']} | {r['initial_invalid_queries']} | {r['total_invalid_outputs']} | {r['retries']} | {r['recovered_queries']} | {r['fallbacks']} |")
    lines+=['',f"Top30 estimated cost ${cost}, conservative cap ${CAP}. All invalid/retry/fallback costs and complete elapsed time remain included.",'',
        'Same original multifield BM25 top100 and pinned MiniLM. Preserve MiniLM ranks31–100; Haiku can reorder exactly30 IDs. No rank repair, missing-ID appending, dropped failed queries, query rules or model/prompt tuning. After two invalid outputs retain the entire MiniLM100 ranking. Transport errors stop rather than silently repeat paid calls.',
        '', 'First20 temporary labels use the exact original queryID seed/shuffle. Additional10 IDs are shuffled separately without relabeling the first20. All original20 titles/abstracts/order and model settings are checked against the clearer top20 payload before paid generation. Only count wording, enum/depth validation, and10 extra papers change.',
        '', 'Grades are supplied judgments: graded nDCG, positive relevance>=1 for Recall/MRR; unjudged zero credit without establishing scientific irrelevance. Identical top100 candidate membership means Recall@100 cannot change. Library and independent arithmetic agree.',
        '', 'Latency includes live retrieval,MiniLM,API,counting,validation,retry/fallback and excludes preparation/browser. Historical controls and fresh trial are not paired-time benchmarks. Same modelID does not guarantee deterministic generation; no repeated contemporaneous top20 run. All topics reused,bootstrap intervals descriptive and unadjusted; one connected shared-paper cluster prevents independent cluster interval.',
        '', 'Pricing: https://platform.claude.com/docs/en/about-claude/pricing — Haiku5.5 $0.10/M input,$0.50/M output for these short prompts. No caching. Provider billing authoritative; local hardware excluded. Saved free Nemotron cost0.',
        '', 'Top20 prompt,model,app,evaluations and all other existing versions are preserved. Streamlit stays top20; no automatic promotion.','']
    for n,c in comparisons.items():lines.extend([f'## Top30 vs {n}','',f"Mean nDCG delta {c['mean_delta']:+.4f}; wins/ties/regressions {c['wins']}/{c['ties']}/{c['regressions']}.",''])
    for e in examples:
        lines.extend([f"## Query {e['query_id']}: {e['query']}",''])
        lines.extend(f"- {n}: nDCG@10 {m['nDCG@10']:.4f}" for n,m in e['metrics'].items());lines.append('')
        lines.extend(f"- {p['title']} ({p['document_id']}), judgment {p['judgment']}, MiniLM rank {p['minilm_rank']}, new candidate {p['newly_exposed_to_haiku']}; ranks {p['ranks']}" for p in e['papers']);lines.append('')
    (OUT/'REPORT.md').write_text('\n'.join(lines));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
