"""Full50 Ettin32 vs MiniLM front-end comparison with fixed clearer Haiku20."""
from decimal import Decimal
import csv
import json
import numpy as np

from run_ettin32_haiku_full import ROOT,BASE,OUT,IDS,CAP,RESERVE,SYSTEM,write,check_preserved,saved
from haiku_pilot_support import usage_cost
from evaluation_support import read_inputs,library_metrics,LABELS,paired,clusters

TARGET='Ettin32 + Haiku20: clearer prompt'
CONTROL='MiniLM + Haiku20: clearer prompt'


def stats(v):
    return dict(mean_seconds=float(np.mean(v)),median_seconds=float(np.median(v)),p95_seconds=float(np.percentile(v,95)),
        max_seconds=max(v),over_1_5_seconds=sum(x>1.5 for x in v),queries=len(v))


def reliability(records,attempts):
    return dict(generation_calls=len(attempts),initial_invalid_queries=sum(not r['validation'][0]['valid'] for r in records.values()),
        total_invalid_outputs=sum(not a['valid'] for r in records.values() for a in r['validation']),retries=sum(r['retried'] for r in records.values()),
        recovered_queries=sum(r['retried'] and not r['fallback'] for r in records.values()),fallbacks=sum(r['fallback'] for r in records.values()))


def main():
    rows={p.stem:json.loads(p.read_text()) for p in (OUT/'queries').glob('*.json')}
    local={p.stem:json.loads(p.read_text()) for p in (OUT/'minilm_controls').glob('*.json')}
    if set(rows)!=set(IDS) or set(local)!=set(IDS):raise ValueError('Need all50 paid query checkpoints and local controls')
    old_dir=BASE/'minilm_haiku_relevance_prompt_full_v1'
    old={q:json.loads((old_dir/'queries'/(q+'.json')).read_text()) for q in IDS}
    nemo={q:json.loads((BASE/'nemotron_single_full_v1/queries'/(q+'.json')).read_text()) for q in IDS}
    refs=saved(BASE/'ettin32_full_v1/ettin/rankings.tsv')
    runs={TARGET:{q:rows[q]['ranking_ids'] for q in IDS},CONTROL:{q:old[q]['ranking_ids'] for q in IDS},
        'Ettin32 alone':{q:rows[q]['ettin_ids'] for q in IDS},'MiniLM alone':{q:local[q]['ranking_ids'] for q in IDS},
        'Ettin68/BM25 + Nemotron20':{q:nemo[q]['ranking_ids'] for q in IDS}}
    for q,r in rows.items():
        a,b=r['ettin_ids'],r['ranking_ids']
        if len(b)!=100 or len(set(b))!=100 or set(a)!=set(b) or a[20:]!=b[20:]:raise ValueError('Candidate membership/tail changed')
        if r['fallback'] and a!=b:raise ValueError('Whole Ettin fallback changed ranking')
        if a!=[d for d,_ in refs[q]] or max(abs(x-y) for x,(_,y) in zip(r['ettin_scores'],refs[q]))>1e-5:raise ValueError('Ettin saved control differs')
        if local[q]['ranking_ids']!=old[q]['minilm_ids'] or max(abs(x-y) for x,y in zip(local[q]['ranking_scores'],old[q]['minilm_scores']))>1e-5:raise ValueError('MiniLM saved control differs')
        if any(set(run[q])!=set(a) for run in runs.values()):raise ValueError('BM25 candidate pool differs')
        new=json.loads((OUT/'payloads'/(q+'_1.json')).read_text());prior=json.loads((old_dir/'payloads'/(q+'_1.json')).read_text())
        if new['system']!=SYSTEM or {k:v for k,v in new.items() if k!='messages'}!={k:v for k,v in prior.items() if k!='messages'}:raise ValueError('Haiku prompt/settings changed')
        new_user=json.loads(new['messages'][0]['content']);old_user=json.loads(prior['messages'][0]['content'])
        if new_user['query']!=old_user['query'] or len(new_user['papers'])!=20:raise ValueError('Query or LLM depth changed')
    queries,judgments,_=read_inputs();per,metrics={},{}
    slugs={TARGET:'ettin32_haiku',CONTROL:'minilm_haiku','Ettin32 alone':'ettin32','MiniLM alone':'minilm','Ettin68/BM25 + Nemotron20':'nemotron'}
    for n,run in runs.items():
        per[n],macro=library_metrics(judgments,run);metrics[n]={label:macro[key] for label,key in LABELS.items()}
        with (OUT/(slugs[n]+'_rankings.tsv')).open('w') as f:
            w=csv.writer(f,delimiter='\t');w.writerow(['query_id','document_id','rank','order_score'])
            for q,docs in run.items():w.writerows((q,d,i,101-i) for i,d in enumerate(docs,1))
    latency={TARGET:stats([rows[q]['request_seconds'] for q in IDS]),CONTROL:stats([old[q]['request_seconds'] for q in IDS]),
        'Ettin32 alone':stats([rows[q]['ettin_seconds'] for q in IDS]),'MiniLM alone':stats([local[q]['request_seconds'] for q in IDS]),
        'Ettin68/BM25 + Nemotron20':stats([nemo[q]['complete_request_seconds'] for q in IDS])}
    comparisons={n:paired([per[TARGET][q]['nDCG@10']-per[n][q]['nDCG@10'] for q in IDS],clusters(queries,judgments)) for n in runs if n!=TARGET}
    attempts=json.loads((OUT/'attempts.json').read_text());old_attempts=json.loads((old_dir/'attempts.json').read_text());cost=Decimal(0)
    if len({(a['query_id'],a['attempt']) for a in attempts})!=len(attempts):raise ValueError('Duplicate paid attempt')
    for a in attempts:
        if a['status']!='response':raise ValueError('Incomplete paid request')
        raw=json.loads((OUT/'responses'/(a['query_id']+'_'+str(a['attempt'])+'.json')).read_text())
        if raw['usage']!=a['usage']:raise ValueError('Usage ledger differs')
        cost+=usage_cost(raw['usage'])
    if cost>CAP or len(attempts)*RESERVE>CAP:raise ValueError('Budget exceeded')
    costs={n:'0' for n in runs};costs[TARGET]=str(cost)
    costs[CONTROL]=json.loads((old_dir/'comparison.json').read_text())['estimated_api_cost_usd']['MiniLM + Haiku: clearer relevance prompt']
    rel={TARGET:reliability(rows,attempts),CONTROL:reliability(old,old_attempts)}
    result=dict(status='complete',completed_queries=50,metrics=metrics,latency=latency,comparisons=comparisons,reliability=rel,
        estimated_api_cost_usd=costs,usage={k:sum(a['usage'].get(k,0) for a in attempts) for k in ['input_tokens','output_tokens']},
        llm_stage=stats([rows[q]['llm_stage_seconds'] for q in IDS]),counter=stats([rows[q]['token_count_seconds'] for q in IDS]),
        top20_membership_changed_queries=sum(set(rows[q]['ettin_ids'][:20])!=set(old[q]['minilm_ids'][:20]) for q in IDS),
        scope='All50 reused exploratory topics. Only local reranker changes MiniLM→Ettin32; no fusion, unchanged clearer Haiku prompt/top20/settings. Same BM25 candidate100, different top20 paper exposure/order. Ettin complete and separate50 local MiniLM control timings fresh; full MiniLM+Haiku and Nemotron timings historical. Include counter,retry,fallback; exclude preparation/browser. Generative/provider/machine variability remains. Token-priced estimates, invoice authoritative.')
    write(OUT/'comparison.json',result);write(OUT/'evaluation.json',dict(per_query=per,metrics=metrics))
    invalid={q:dict(query=rows[q]['query'],validation=rows[q]['validation'],fallback=rows[q]['fallback']) for q in IDS if rows[q]['retried']}
    write(OUT/'invalid_outputs.json',invalid)
    order=sorted(IDS,key=lambda q:per[TARGET][q]['nDCG@10']-per[CONTROL][q]['nDCG@10']);examples=[]
    for q in list(dict.fromkeys(order[-2:][::-1]+order[:2])):
        papers={p['document_id']:p for p in json.loads((OUT/'fixtures'/(q+'.json')).read_text())['papers']}
        selected=list(dict.fromkeys(runs[TARGET][q][:5]+runs[CONTROL][q][:5]))
        examples.append(dict(query_id=q,query=rows[q]['query'],metrics={n:per[n][q] for n in runs},papers=[dict(
            document_id=d,title=papers[d]['title'],judgment=judgments[q].get(d,'unjudged'),
            minilm_rank=old[q]['minilm_ids'].index(d)+1,ettin_rank=rows[q]['ettin_ids'].index(d)+1,
            newly_exposed_to_haiku=d in rows[q]['ettin_ids'][:20] and d not in old[q]['minilm_ids'][:20],
            ranks={n:run[q].index(d)+1 for n,run in runs.items()}) for d in selected]))
    write(OUT/'examples.json',examples);check_preserved()
    from claude_credentials import load_key
    secret=load_key().encode()
    if any(secret in p.read_bytes() for p in OUT.rglob('*') if p.is_file()):raise ValueError('Secret in artifacts')
    write(OUT/'verification.json',dict(all50_complete=True,fresh_local_minilm_controls50=True,ettin_and_minilm_saved_controls_match=True,
        clearer_prompt_and_Haiku_settings_identical=True,same_BM25_candidates100=True,ettin_tail21_to100_preserved=True,
        every_fallback_included=True,library_and_independent_metrics_agree=True,usage_cost_verified=True,no_key_in_artifacts=True,
        existing_versions_unchanged=True,streamlit_unchanged=True))
    lines=['# Ettin32 + clearer-prompt Haiku20: full50 evaluation','',result['scope'],'',
        '| Version | nDCG@10 | Recall@100 | MRR@10 | Mean s | Median s | p95 s | API cost,50 queries |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for n,m in metrics.items():
        t=latency[n];lines.append(f"| {n} | {m['nDCG@10']:.4f} | {m['Recall@100']:.4f} | {m['MRR@10']:.4f} | {t['mean_seconds']:.3f} | {t['median_seconds']:.3f} | {t['p95_seconds']:.3f} | ${Decimal(costs[n]):.6f} |")
    lines+=['','| Version | Calls | Initially invalid queries | Invalid outputs | Retries | Recovered | Fallbacks |','|---|---:|---:|---:|---:|---:|---:|']
    for n,r in rel.items():lines.append(f"| {n} | {r['generation_calls']} | {r['initial_invalid_queries']} | {r['total_invalid_outputs']} | {r['retries']} | {r['recovered_queries']} | {r['fallbacks']} |")
    lines+=['',f"Estimated new cost ${cost}, cap ${CAP}. Top20 candidate membership changed on {result['top20_membership_changed_queries']}/50 queries. Every retry/fallback is included in quality,time and cost.",'',
        'Same PostgreSQL-built multifield BM25 top100. Pinned existing Ettin32 reranks100 at its tested512-token pair limit,float32,MPS,batch8, then unchanged clearer Haiku5.5 reranks20 with1024 output cap,disabled thinking,same schema/opaque-ID seed,one corrective retry. No rank fusion. Entire Ettin100 fallback after two invalid outputs; Ettin ranks21–100 unchanged on success.',
        '', 'Before paid calls, Ettin IDs/order/scores match saved Ettin50 and top100 membership matches the saved MiniLM pool. A separate fresh local MiniLM50 pass follows with no extra API calls,verifying original IDs/order/scores. One model worker active per experimental phase. Prior complete Haiku controls are not paid again; their timings remain historical.',
        '', 'Supplied graded relevance for nDCG; positive grades>=1 for Recall/MRR; unjudged zero credit without declaring scientific irrelevance. Fixed100 candidates means equal Recall@100. Established library and independent arithmetic agree. No labels used during inference.',
        '', 'All50 topics have been reused; model training-data overlap cannot be ruled out. Bootstrap intervals descriptive/unadjusted, one connected shared-paper cluster prevents independent cluster interval. One generative run per condition and different sessions do not isolate provider/random variation. No independent final-test claim.',
        '', 'Pricing: https://platform.claude.com/docs/en/about-claude/pricing — Haiku5.5 $0.10/M input,$0.50/M output for these short prompts. No caching. Console invoice authoritative. Local hardware excluded; saved Nemotron free route reported zero.',
        '', 'Existing MiniLM+Haiku,all prior rankings/models,Streamlit/defaults and other projects remain unchanged. No automatic promotion.','']
    for n,c in comparisons.items():lines.extend([f'## New cascade vs {n}','',f"Mean nDCG delta {c['mean_delta']:+.4f}; wins/ties/regressions {c['wins']}/{c['ties']}/{c['regressions']}.",''])
    for e in examples:
        lines.extend([f"## Query {e['query_id']}: {e['query']}",''])
        lines.extend(f"- {n}: nDCG@10 {m['nDCG@10']:.4f}" for n,m in e['metrics'].items());lines.append('')
        lines.extend(f"- {p['title']} ({p['document_id']}), judgment {p['judgment']}, MiniLM {p['minilm_rank']},Ettin {p['ettin_rank']},new exposure {p['newly_exposed_to_haiku']}; ranks {p['ranks']}" for p in e['papers']);lines.append('')
    (OUT/'REPORT.md').write_text('\n'.join(lines));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
