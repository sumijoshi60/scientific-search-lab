"""Evaluate a frozen prompt-only change on the same50 MiniLM/Haiku inputs."""
from decimal import Decimal
import csv
import json
import numpy as np

from run_haiku_relevance_prompt_full import ROOT,BASE,OUT,IDS,CAP,RESERVE,SYSTEM,ORIGINAL_SYSTEM,write,check_preserved
from haiku_pilot_support import usage_cost
from evaluation_support import read_inputs,library_metrics,LABELS,paired,clusters

TARGET='MiniLM + Haiku: clearer relevance prompt'
CONTROL='MiniLM + Haiku: original prompt'


def stats(v):
    return dict(mean_seconds=float(np.mean(v)),median_seconds=float(np.median(v)),p95_seconds=float(np.percentile(v,95)),
        max_seconds=max(v),over_1_5_seconds=sum(x>1.5 for x in v),queries=len(v))


def main():
    rows={p.stem:json.loads(p.read_text()) for p in (OUT/'queries').glob('*.json')}
    if set(rows)!=set(IDS):raise ValueError('All50 queries must be complete')
    old={q:json.loads((BASE/'minilm_haiku_full_v1/queries'/(q+'.json')).read_text()) for q in IDS}
    nemo={q:json.loads((BASE/'nemotron_single_full_v1/queries'/(q+'.json')).read_text()) for q in IDS}
    runs={TARGET:{q:rows[q]['ranking_ids'] for q in IDS},CONTROL:{q:old[q]['ranking_ids'] for q in IDS},
        'MiniLM alone':{q:rows[q]['minilm_ids'] for q in IDS},'Ettin fusion + Nemotron20':{q:nemo[q]['ranking_ids'] for q in IDS}}
    for q,r in rows.items():
        a,b=r['minilm_ids'],r['ranking_ids']
        if len(b)!=100 or len(set(b))!=100 or set(a)!=set(b) or a[20:]!=b[20:]:raise ValueError('Candidate identity/tail changed')
        if r['fallback'] and a!=b:raise ValueError('Incorrect fallback')
        if a!=old[q]['minilm_ids'] or max(abs(x-y) for x,y in zip(r['minilm_scores'],old[q]['minilm_scores']))>1e-5:
            raise ValueError('MiniLM control differs from original run')
        if any(set(run[q])!=set(a) for run in runs.values()):raise ValueError('Candidate pools differ')
        old_dir=ROOT/'resource_pilots/minilm_haiku_pilot_v1' if q in ['1','12','25','38','50'] else BASE/'minilm_haiku_full_v1'
        new_payload=json.loads((OUT/'payloads'/(q+'_1.json')).read_text());old_payload=json.loads((old_dir/'payloads'/(q+'_1.json')).read_text())
        if new_payload['system']!=SYSTEM or old_payload['system']!=ORIGINAL_SYSTEM:raise ValueError('Prompt differs from frozen text')
        if {k:v for k,v in new_payload.items() if k!='system'}!={k:v for k,v in old_payload.items() if k!='system'}:
            raise ValueError('Anything besides the system prompt changed')
    queries,judgments,_=read_inputs();per,metrics={},{}
    slugs={TARGET:'clearer_prompt',CONTROL:'original_prompt','MiniLM alone':'minilm','Ettin fusion + Nemotron20':'nemotron'}
    for n,run in runs.items():
        per[n],macro=library_metrics(judgments,run);metrics[n]={label:macro[key] for label,key in LABELS.items()}
        with (OUT/(slugs[n]+'_rankings.tsv')).open('w') as f:
            w=csv.writer(f,delimiter='\t');w.writerow(['query_id','document_id','rank','order_score'])
            for q,docs in run.items():w.writerows((q,d,i,101-i) for i,d in enumerate(docs,1))
    latency={TARGET:stats([rows[q]['request_seconds'] for q in IDS]),CONTROL:stats([old[q]['request_seconds'] for q in IDS]),
        'MiniLM alone':stats([rows[q]['minilm_seconds'] for q in IDS]),'Ettin fusion + Nemotron20':stats([nemo[q]['complete_request_seconds'] for q in IDS])}
    comparisons={n:paired([per[TARGET][q]['nDCG@10']-per[n][q]['nDCG@10'] for q in IDS],clusters(queries,judgments)) for n in runs if n!=TARGET}
    attempts=json.loads((OUT/'attempts.json').read_text());cost=Decimal(0)
    if len({(a['query_id'],a['attempt']) for a in attempts})!=len(attempts):raise ValueError('Duplicate paid attempts')
    for a in attempts:
        if a['status']!='response':raise ValueError('Incomplete paid request')
        raw=json.loads((OUT/'responses'/(a['query_id']+'_'+str(a['attempt'])+'.json')).read_text())
        if raw['usage']!=a['usage']:raise ValueError('Usage ledger mismatch')
        cost+=usage_cost(raw['usage'])
    if cost>CAP or len(attempts)*RESERVE>CAP:raise ValueError('Budget exceeded')
    old_cost=json.loads((BASE/'minilm_haiku_full_v1/comparison.json').read_text())['estimated_cost_usd']
    costs={TARGET:str(cost),CONTROL:old_cost,'MiniLM alone':'0','Ettin fusion + Nemotron20':'0'}
    result=dict(status='complete',completed_queries=50,metrics=metrics,latency=latency,comparisons=comparisons,
        estimated_api_cost_usd=costs,generation_calls=len(attempts),retries=sum(r['retried'] for r in rows.values()),fallbacks=sum(r['fallback'] for r in rows.values()),
        usage={k:sum(a['usage'].get(k,0) for a in attempts) for k in ['input_tokens','output_tokens']},
        llm_stage=stats([rows[q]['llm_stage_seconds'] for q in IDS]),counter=stats([rows[q]['token_count_seconds'] for q in IDS]),
        scope='One frozen general relevance-rubric prompt on all50 reused exploratory topics; no query examples or adjustments. Exact same first user messages and non-system API settings as saved original Haiku run. New timing fresh, original complete Haiku/Nemotron timing historical; loading/warmup/browser excluded, counter/retry/fallback included. Generative/provider variability remains; no contemporaneous repeated original-prompt control. Token-priced estimates, Console invoice authoritative.')
    write(OUT/'comparison.json',result);write(OUT/'evaluation.json',dict(per_query=per,metrics=metrics))
    order=sorted(IDS,key=lambda q:per[TARGET][q]['nDCG@10']-per[CONTROL][q]['nDCG@10']);examples=[]
    for q in list(dict.fromkeys(order[-2:][::-1]+order[:2])):
        papers={p['document_id']:p for p in json.loads((OUT/'fixtures'/(q+'.json')).read_text())['papers']}
        selected=list(dict.fromkeys(runs[TARGET][q][:5]+runs[CONTROL][q][:5]))
        examples.append(dict(query_id=q,query=rows[q]['query'],metrics={n:per[n][q] for n in runs},papers=[dict(
            document_id=d,title=papers[d]['title'],judgment=judgments[q].get(d,'unjudged'),minilm_rank=rows[q]['minilm_ids'].index(d)+1,
            ranks={n:run[q].index(d)+1 for n,run in runs.items()}) for d in selected]))
    write(OUT/'examples.json',examples);check_preserved()
    from claude_credentials import load_key
    secret=load_key().encode()
    if any(secret in p.read_bytes() for p in OUT.rglob('*') if p.is_file()):raise ValueError('Secret in artifacts')
    write(OUT/'verification.json',dict(all50_complete=True,only_initial_system_prompt_changed=True,first_user_messages_byte_identical=True,
        model_and_API_settings_unchanged=True,minilm_control_ids_order_scores_match=True,candidate_identity_and_tail_preserved=True,
        fallback_queries_included=True,library_and_independent_metrics_agree=True,usage_cost_and_reservations_verified=True,
        existing_versions_unchanged=True,no_key_in_artifacts=True,streamlit_unchanged=True))
    lines=['# Clearer Haiku relevance prompt: full50 evaluation','',result['scope'],'',
        '| Version | nDCG@10 | Recall@100 | MRR@10 | Mean s | Median s | p95 s | API cost,50 queries |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for n,m in metrics.items():
        t=latency[n];lines.append(f"| {n} | {m['nDCG@10']:.4f} | {m['Recall@100']:.4f} | {m['MRR@10']:.4f} | {t['mean_seconds']:.3f} | {t['median_seconds']:.3f} | {t['p95_seconds']:.3f} | ${Decimal(costs[n]):.6f} |")
    lines+=['',f"{len(attempts)} generations, {result['retries']} corrective retries, {result['fallbacks']} full-MiniLM fallbacks. Estimated total ${cost}, conservative application cap ${CAP}.",'',
        'Only the initial system prompt changes. Same PostgreSQL-built multifield BM25 candidates, pinned MiniLM,20 paper titles/abstracts, input order, queryID-seeded opaque IDs, modelID, JSON schema,1024 output cap, disabled thinking, omitted sampling parameters, and one corrective retry. The first user-message text matches the original saved request exactly before every paid call. MiniLM ranks21–100 remain unchanged.',
        '', 'One global rubric was frozen before inference: direct answers/evidence ahead of partial answers and background mentions; requested relationship/population/setting; synonyms; contradictory findings remain relevant; no invented evidence. No query-specific examples, answer-sheet labels, per-query rules, prompt sweep or quality-based reruns.',
        '', 'Supplied graded judgments score nDCG, positive grades>=1 score Recall/MRR; unjudged gets zero credit without establishing scientific irrelevance. Established library and independent arithmetic agree. Recall@100 cannot change with identical100 candidates. Fallbacks stay in averages.',
        '', 'Latency measures real complete engine requests including free counting,validation,retry/fallback; exclude preparation/browser. Baseline complete requests are historical. One request per prompt per topic does not isolate stochastic/provider drift; same modelID is not a guarantee of deterministic generation. These repeatedly reused topics do not form an independent final test. Paired5000-draw bootstrap intervals are descriptive and unadjusted; shared-paper graph is one connected cluster.',
        '', 'Pricing: https://platform.claude.com/docs/en/about-claude/pricing — Haiku5.5 $0.10/M input,$0.50/M output for these short prompts. No caching. Provider billing authoritative; local hardware excluded. Saved free Nemotron cost0.',
        '', 'All earlier versions, saved results, Streamlit source/default and current prompt remain unchanged. No automatic promotion.','',
        '## Frozen new prompt','','```text',SYSTEM,'```','']
    for n,c in comparisons.items():lines.extend([f'## New prompt vs {n}','',f"Mean nDCG delta {c['mean_delta']:+.4f}; wins/ties/regressions {c['wins']}/{c['ties']}/{c['regressions']}.",''])
    for e in examples:
        lines.extend([f"## Query {e['query_id']}: {e['query']}",''])
        lines.extend(f"- {n}: nDCG@10 {m['nDCG@10']:.4f}" for n,m in e['metrics'].items());lines.append('')
        lines.extend(f"- {p['title']} ({p['document_id']}), judgment {p['judgment']}; ranks {p['ranks']}" for p in e['papers']);lines.append('')
    (OUT/'REPORT.md').write_text('\n'.join(lines));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
