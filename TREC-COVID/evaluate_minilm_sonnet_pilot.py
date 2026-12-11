"""Same-five-topic comparison after the Sonnet inference checkpoints finish."""
from decimal import Decimal
import csv
import json
from statistics import mean,median

from run_minilm_sonnet_pilot import OUT,HAIKU,BASE,IDS,write,check_preserved
from sonnet_pilot_support import usage_cost,CAP
from evaluation_support import read_inputs,library_metrics,LABELS


def main():
    data=json.loads((OUT/'measurements.json').read_text());rows=data['queries']
    if set(rows)!=set(IDS):raise ValueError('Five complete queries required')
    haiku=json.loads((HAIKU/'measurements.json').read_text())['queries']
    controls={q:json.loads((OUT/'controls'/(q+'.json')).read_text()) for q in IDS}
    old={q:json.loads((BASE/'nemotron_single_full_v1/queries'/(q+'.json')).read_text()) for q in IDS}
    runs={'MiniLM':{q:rows[q]['minilm_ids'] for q in IDS},
        'MiniLM + Haiku':{q:haiku[q]['ranking_ids'] for q in IDS},
        'MiniLM + Sonnet':{q:rows[q]['ranking_ids'] for q in IDS},
        'Ettin-68M / BM25':{q:controls[q]['ranking_ids'] for q in IDS},
        'Ettin fusion + Nemotron':{q:old[q]['ranking_ids'] for q in IDS}}
    for q,r in rows.items():
        a,b=r['minilm_ids'],r['ranking_ids']
        if a!=haiku[q]['minilm_ids']:raise ValueError('MiniLM comparator changed')
        if len(b)!=100 or len(set(b))!=100 or set(a)!=set(b) or a[20:]!=b[20:]:raise ValueError('Invalid membership/tail')
        if r['fallback'] and a!=b:raise ValueError('Fallback changed ranking')
        if any(set(run[q])!=set(a) for run in runs.values()):raise ValueError('Different candidate pool')
        new=json.loads((OUT/'payloads'/(q+'_1.json')).read_text());prior=json.loads((HAIKU/'payloads'/(q+'_1.json')).read_text())
        if {k:v for k,v in new.items() if k not in ['model','thinking']}!={k:v for k,v in prior.items() if k not in ['model','thinking']}:
            raise ValueError('Input/output contract differs beyond model/thinking adapter')
    queries,judgments,_=read_inputs();judgments={q:judgments[q] for q in IDS}
    per,metrics={},{}
    for name,run in runs.items():
        per[name],macro=library_metrics(judgments,run)
        metrics[name]={label:macro[key] for label,key in LABELS.items()}
        with (OUT/(name.replace(' / ','_').replace(' + ','_').replace(' ','_')+'_rankings.tsv')).open('w') as f:
            writer=csv.writer(f,delimiter='\t');writer.writerow(['query_id','document_id','rank','order_score'])
            for q,docs in run.items():writer.writerows((q,d,i,101-i) for i,d in enumerate(docs,1))
    timings={'MiniLM':[rows[q]['baseline_seconds'] for q in IDS],
        'MiniLM + Haiku':[haiku[q]['request_seconds'] for q in IDS],
        'MiniLM + Sonnet':[rows[q]['request_seconds'] for q in IDS],
        'Ettin-68M / BM25':[controls[q]['request_seconds'] for q in IDS],
        'Ettin fusion + Nemotron':[old[q]['complete_request_seconds'] for q in IDS]}
    latency={n:dict(mean_seconds=mean(v),median_seconds=median(v),max_seconds=max(v),
                   historical=n in ['MiniLM + Haiku','Ettin fusion + Nemotron']) for n,v in timings.items()}
    comparisons={}
    for n in runs:
        if n=='MiniLM + Sonnet':continue
        delta=[per['MiniLM + Sonnet'][q]['nDCG@10']-per[n][q]['nDCG@10'] for q in IDS]
        comparisons[n]=dict(mean_ndcg_delta=mean(delta),wins=sum(d>1e-12 for d in delta),ties=sum(abs(d)<=1e-12 for d in delta),losses=sum(d< -1e-12 for d in delta))
    attempts=json.loads((OUT/'attempts.json').read_text())
    if any(a['status']!='response' for a in attempts):raise ValueError('Incomplete paid attempts need inspection')
    cost=Decimal(0)
    for a in attempts:
        raw=json.loads((OUT/'responses'/(a['query_id']+'_'+str(a['attempt'])+'.json')).read_text())
        if raw['usage']!=a['usage']:raise ValueError('Ledger usage differs')
        cost+=usage_cost(raw['usage'])
    if cost>CAP:raise ValueError('Cost cap exceeded')
    usage={k:sum(a['usage'].get(k,0) for a in attempts) for k in ['input_tokens','output_tokens']}
    haiku_cost=json.loads((HAIKU/'measurements.json').read_text())['estimated_total_cost_usd']
    costs={'MiniLM':'0','MiniLM + Haiku':haiku_cost,'MiniLM + Sonnet':str(cost),'Ettin-68M / BM25':'0','Ettin fusion + Nemotron':'0'}
    result=dict(status='complete',query_ids=IDS,metrics=metrics,latency=latency,comparisons=comparisons,
        estimated_api_cost_usd=costs,sonnet_generation_calls=len(attempts),usage=usage,
        sonnet_retries=sum(r['retried'] for r in rows.values()),sonnet_fallbacks=sum(r['fallback'] for r in rows.values()),
        sonnet_llm_stage_mean_seconds=mean(rows[q]['llm_stage_seconds'] for q in IDS),
        sonnet_counter_mean_seconds=mean(rows[q]['token_count_seconds'] for q in IDS),
        scope='Five reused exploratory topics only. Sonnet/MiniLM and Ettin/BM25 freshly timed; Haiku/Nemotron timings historical. Complete elapsed requests include free token count/retry/fallback, exclude preparation/browser. Same Haiku/Sonnet paper inputs, model-specific no-upfront-thinking adapters; Nemotron uses different intermediate reranker. Cost from recorded token usage and official pricing, not provider invoice.')
    write(OUT/'comparison.json',result);write(OUT/'evaluation.json',dict(per_query=per,metrics=metrics))
    fixture=json.loads((HAIKU/'candidates.json').read_text());examples=[]
    for q in IDS:
        papers={p['document_id']:p for p in fixture[q]['papers']}
        selected=list(dict.fromkeys(runs['MiniLM + Sonnet'][q][:5]+runs['MiniLM + Haiku'][q][:5]))
        examples.append(dict(query_id=q,query=rows[q]['query'],metrics={n:per[n][q] for n in runs},
            papers=[dict(document_id=d,title=papers[d]['title'],judgment=judgments[q].get(d,'unjudged'),
                ranks={n:run[q].index(d)+1 for n,run in runs.items()}) for d in selected]))
    write(OUT/'examples.json',examples);check_preserved()
    from claude_credentials import load_key
    key=load_key().encode()
    if any(key in p.read_bytes() for p in OUT.rglob('*') if p.is_file()):raise ValueError('Secret in artifacts')
    write(OUT/'verification.json',dict(all5_complete=True,haiku_inputs_identical_except_model_and_thinking=True,
        existing_versions_unchanged=True,candidate_identity_and_tail_preserved=True,fallbacks_included=True,
        established_library_and_direct_arithmetic_agree=True,usage_and_cost_verified=True,no_key_in_artifacts=True,
        streamlit_unchanged=True,full50_not_run=True))
    lines=['# Five-query MiniLM + Sonnet pilot','',result['scope'],'',
        '| Version | nDCG@10 | Recall@100 | MRR@10 | Mean seconds | API cost, five queries |',
        '|---|---:|---:|---:|---:|---:|']
    for n,m in metrics.items():
        lines.append(f"| {n} | {m['nDCG@10']:.4f} | {m['Recall@100']:.4f} | {m['MRR@10']:.4f} | {latency[n]['mean_seconds']:.3f} | ${Decimal(costs[n]):.6f} |")
    lines+=['',f"Sonnet: {len(attempts)} generations, {result['sonnet_retries']} corrective retries, {result['sonnet_fallbacks']} fallbacks; {usage['input_tokens']} input/{usage['output_tokens']} output tokens. Estimated total ${cost}, application cap ${CAP}.",'',
        f"Mean Sonnet stage {result['sonnet_llm_stage_mean_seconds']:.3f}s, including free token counter {result['sonnet_counter_mean_seconds']:.3f}s. MiniLM preparation {data['preparation_seconds']:.3f}s and control preparation {data['control_preparation_seconds']:.3f}s excluded.",'',
        'Haiku and Sonnet receive identical prompts,20 paper texts, order, opaque IDs, schema and output limit. Sonnet uses its documented between_tools mode to turn off up-front thinking; no tools are enabled. Haiku uses thinking disabled. No temperatures, model seeds, per-query tuning, prompt changes or cherry-picked reruns.',
        '', 'All versions retain the same100-paper candidate pool, so Recall@100 stays fixed. Only MiniLM top20 can be reordered by Sonnet/Haiku. Supplied graded judgments score nDCG; positive grades>=1 score Recall/MRR. Unjudged gets zero evaluation credit without establishing scientific irrelevance.',
        '', 'Local methods have zero API charge, excluding hardware/electricity. Nemotron cost is reported zero on its saved free route. Claude prices are token-based estimates; Console billing is authoritative.',
        '', 'Official pricing: https://platform.claude.com/docs/en/about-claude/pricing — Sonnet5.5 input $2/M, output $10/M; Haiku5.5 input $0.10/M, output $0.50/M for these short prompts. No caching used.',
        '', 'Model setting: https://platform.claude.com/docs/en/models/sonnet-5-5/whats-new-sonnet-5-5 — between_tools is the no-upfront-thinking adapter for Sonnet5.5. Its standard effort default remains high.',
        '', 'These five reused queries cannot establish a full50 winner. Existing results, models, indexes, Streamlit and defaults remain unchanged. No full50 Sonnet study was run.','']
    for n,c in comparisons.items():
        lines.extend([f"## Sonnet vs {n}",'',f"nDCG difference {c['mean_ndcg_delta']:+.4f}; wins/ties/losses {c['wins']}/{c['ties']}/{c['losses']}.",''])
    for e in examples:
        lines.extend([f"## Query {e['query_id']}: {e['query']}",''])
        lines.extend(f"- {n}: nDCG@10 {m['nDCG@10']:.4f}" for n,m in e['metrics'].items());lines.append('')
        lines.extend(f"- {p['title']} ({p['document_id']}), judgment {p['judgment']}, ranks {p['ranks']}" for p in e['papers']);lines.append('')
    (OUT/'REPORT.md').write_text('\n'.join(lines))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
