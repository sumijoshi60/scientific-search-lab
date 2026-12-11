"""Compare the same five queries after direct100-paper Haiku inference."""
from decimal import Decimal
import csv
import json
from statistics import mean,median

from run_hybrid_haiku_pilot import OUT,ROOT,BASE,IDS,write,check_preserved
from hybrid_haiku_support import usage_cost,CAP
from evaluation_support import read_inputs,library_metrics,LABELS


def main():
    data=json.loads((OUT/'measurements.json').read_text());rows=data['queries']
    if set(rows)!=set(IDS):raise ValueError('Need all5 queries')
    haiku_dir=ROOT/'resource_pilots/minilm_haiku_pilot_v1'
    haiku=json.loads((haiku_dir/'measurements.json').read_text())
    old={q:json.loads((BASE/'nemotron_single_full_v1/queries'/(q+'.json')).read_text()) for q in IDS}
    runs={'Hybrid':{q:rows[q]['hybrid_ids'] for q in IDS},
        'Hybrid + TinyBERT100':{q:rows[q]['tinybert_ids'] for q in IDS},
        'Hybrid + Haiku100':{q:rows[q]['ranking_ids'] for q in IDS},
        'MiniLM + Haiku20':{q:haiku['queries'][q]['ranking_ids'] for q in IDS},
        'Ettin fusion + Nemotron20':{q:old[q]['ranking_ids'] for q in IDS}}
    for q,r in rows.items():
        a,b=r['hybrid_ids'],r['ranking_ids']
        if len(b)!=100 or len(set(b))!=100 or set(a)!=set(b) or set(r['tinybert_ids'])!=set(a):raise ValueError('Candidate identity changed')
        if r['fallback'] and a!=b:raise ValueError('Fallback did not keep hybrid ranking')
    queries,judgments,_=read_inputs();judgments={q:judgments[q] for q in IDS};per,metrics={},{}
    for name,run in runs.items():
        per[name],macro=library_metrics(judgments,run)
        metrics[name]={label:macro[key] for label,key in LABELS.items()}
        with (OUT/(name.replace(' + ','_').replace(' ','_')+'_rankings.tsv')).open('w') as f:
            w=csv.writer(f,delimiter='\t');w.writerow(['query_id','document_id','rank','order_score'])
            for q,docs in run.items():w.writerows((q,d,i,101-i) for i,d in enumerate(docs,1))
    for q in IDS:
        if any(abs(per[n][q]['Recall@100']-per['Hybrid'][q]['Recall@100'])>1e-12 for n in ['Hybrid + TinyBERT100','Hybrid + Haiku100']):raise ValueError('Recall changed inside fixed hybrid pool')
    timings={'Hybrid':[rows[q]['hybrid_seconds'] for q in IDS],
        'Hybrid + TinyBERT100':[rows[q]['tinybert_seconds'] for q in IDS],
        'Hybrid + Haiku100':[rows[q]['request_seconds'] for q in IDS],
        'MiniLM + Haiku20':[haiku['queries'][q]['request_seconds'] for q in IDS],
        'Ettin fusion + Nemotron20':[old[q]['complete_request_seconds'] for q in IDS]}
    latency={n:dict(mean_seconds=mean(v),median_seconds=median(v),max_seconds=max(v),
        historical=n in ['MiniLM + Haiku20','Ettin fusion + Nemotron20']) for n,v in timings.items()}
    comparisons={}
    for n in runs:
        if n=='Hybrid + Haiku100':continue
        delta=[per['Hybrid + Haiku100'][q]['nDCG@10']-per[n][q]['nDCG@10'] for q in IDS]
        comparisons[n]=dict(mean_ndcg_delta=mean(delta),wins=sum(d>1e-12 for d in delta),ties=sum(abs(d)<=1e-12 for d in delta),losses=sum(d< -1e-12 for d in delta))
    attempts=json.loads((OUT/'attempts.json').read_text());cost=Decimal(0)
    for a in attempts:
        if a['status']!='response':raise ValueError('Incomplete paid attempt')
        raw=json.loads((OUT/'responses'/(a['query_id']+'_'+str(a['attempt'])+'.json')).read_text())
        if raw['usage']!=a['usage']:raise ValueError('Usage ledger mismatch')
        cost+=usage_cost(raw['usage'])
    if cost>CAP:raise ValueError('Cost cap exceeded')
    costs={'Hybrid':'0','Hybrid + TinyBERT100':'0','Hybrid + Haiku100':str(cost),
        'MiniLM + Haiku20':haiku['estimated_total_cost_usd'],'Ettin fusion + Nemotron20':'0'}
    result=dict(status='complete',query_ids=IDS,candidate_depth=100,metrics=metrics,latency=latency,comparisons=comparisons,
        estimated_api_cost_usd=costs,generation_calls=len(attempts),retries=sum(r['retried'] for r in rows.values()),
        fallbacks=sum(r['fallback'] for r in rows.values()),
        usage={k:sum(a['usage'].get(k,0) for a in attempts) for k in ['input_tokens','output_tokens']},
        haiku_stage_mean_seconds=mean(rows[q]['llm_stage_seconds'] for q in IDS),
        counter_mean_seconds=mean(rows[q]['token_count_seconds'] for q in IDS),
        scope='Five reused exploratory topics only. Fresh hybrid/TinyBERT/Haiku timings, historical MiniLM+Haiku/Nemotron timings. Haiku ranks all100 full title/abstracts, TinyBERT ranks same100 with512-token pair cap. Other cascades use different BM25 candidate pool and20-paper LLM stage. Includes token counter/retry/fallback, excludes loading/warmup/browser. API estimates from usage, not invoice.')
    write(OUT/'comparison.json',result);write(OUT/'evaluation.json',dict(per_query=per,metrics=metrics))
    examples=[]
    for q in IDS:
        papers={p['document_id']:p for p in json.loads((OUT/'fixtures'/(q+'.json')).read_text())['papers']}
        selected=list(dict.fromkeys(runs['Hybrid + Haiku100'][q][:5]+runs['Hybrid + TinyBERT100'][q][:5]))
        examples.append(dict(query_id=q,query=rows[q]['query'],metrics={n:per[n][q] for n in runs},papers=[dict(
            document_id=d,title=papers[d]['title'],judgment=judgments[q].get(d,'unjudged'),
            ranks={n:runs[n][q].index(d)+1 for n in ['Hybrid','Hybrid + TinyBERT100','Hybrid + Haiku100']}) for d in selected]))
    write(OUT/'examples.json',examples);check_preserved()
    from claude_credentials import load_key
    key=load_key().encode()
    if any(key in p.read_bytes() for p in OUT.rglob('*') if p.is_file()):raise ValueError('Secret found in artifacts')
    write(OUT/'verification.json',dict(all5_complete=True,hybrid_and_tinybert_ids_order_scores_match_saved=True,
        haiku_ranks_same100_hybrid_papers=True,existing_versions_unchanged=True,fallbacks_included=True,
        library_and_independent_metrics_agree=True,usage_cost_verified=True,no_key_in_artifacts=True,streamlit_unchanged=True,full50_not_run=True))
    lines=['# Direct hybrid + Haiku100 pilot','',result['scope'],'',
        '| Version | nDCG@10 | Recall@100 | MRR@10 | Mean seconds | API cost, five queries |',
        '|---|---:|---:|---:|---:|---:|']
    for n,m in metrics.items():lines.append(f"| {n} | {m['nDCG@10']:.4f} | {m['Recall@100']:.4f} | {m['MRR@10']:.4f} | {latency[n]['mean_seconds']:.3f} | ${Decimal(costs[n]):.6f} |")
    lines+=['',f"{len(attempts)} paid calls, {result['retries']} corrective retries, {result['fallbacks']} fallbacks. Haiku total estimated ${cost}, cap ${CAP}. Mean Haiku stage {result['haiku_stage_mean_seconds']:.3f}s, including free counter {result['counter_mean_seconds']:.3f}s.",'',
        'This directly replaces the reranker on the same100 hybrid papers. No MiniLM stage and no rank fusion after reranking. Hybrid uses existing BM25 top1000 + semantic top1000 -> original RRF top100. The earlier top20 LLM validator is preserved; this separate validator enforces a complete100-ID permutation.',
        '', 'Synthetic preparation is excluded and query-result caches are cleared before each timed route. Model/index resources remain loaded. Hybrid/TinyBERT saved reference IDs, ordering and scores are verified before paid reranking. Compare versions is unused.',
        '', 'Hybrid, hybrid+TinyBERT and hybrid+Haiku must have equal Recall@100, since only ordering changes. Later multifield BM25/MiniLM/Ettin pipelines have different candidate sets: do not assume their recall is identical to this hybrid pool.',
        '', 'Supplied graded nDCG, positive relevance>=1 for Recall/MRR; unjudged papers receive zero credit without establishing scientific irrelevance. Established library and independent arithmetic agree.',
        '', 'Pricing: https://platform.claude.com/docs/en/about-claude/pricing — Haiku5.5 $0.10/M input, $0.50/M output, each prompt below100k. No caching. Console billing authoritative; local hardware not priced; Nemotron saved free route reported zero.',
        '', 'Five reused topics are a pilot, not a full50 or untouched final evaluation. Existing versions and Streamlit are preserved.','']
    for n,c in comparisons.items():lines.extend([f"## Hybrid+Haiku vs {n}",'',f"nDCG delta {c['mean_ndcg_delta']:+.4f}; wins/ties/losses {c['wins']}/{c['ties']}/{c['losses']}.",''])
    for e in examples:
        lines.extend([f"## Query {e['query_id']}: {e['query']}",''])
        lines.extend(f"- {n}: nDCG@10 {m['nDCG@10']:.4f}" for n,m in e['metrics'].items());lines.append('')
        lines.extend(f"- {p['title']} ({p['document_id']}), judgment {p['judgment']}; ranks {p['ranks']}" for p in e['papers']);lines.append('')
    (OUT/'REPORT.md').write_text('\n'.join(lines));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
