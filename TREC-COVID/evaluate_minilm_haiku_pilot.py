"""Compare the same five topics only, after inference checkpoints are complete."""
import csv
import hashlib
import json
from statistics import mean, median
from pathlib import Path

from run_minilm_haiku_pilot import OUT, BASE, ROOT, IDS, write
from evaluation_support import read_inputs, library_metrics, LABELS


def main():
    data=json.loads((OUT/'measurements.json').read_text())
    rows=data['queries'];control=json.loads((OUT/'current_best_fresh.json').read_text())
    old={q:json.loads((BASE/'nemotron_single_full_v1/queries'/(q+'.json')).read_text()) for q in IDS}
    runs={'MiniLM':{q:rows[q]['minilm_ids'] for q in IDS},
          'MiniLM + Haiku':{q:rows[q]['ranking_ids'] for q in IDS},
          'Ettin-68M / BM25':{q:control[q]['ranking_ids'] for q in IDS},
          'Ettin fusion + Nemotron':{q:old[q]['ranking_ids'] for q in IDS}}
    for q in IDS:
        a,b=runs['MiniLM'][q],runs['MiniLM + Haiku'][q]
        assert len(b)==100 and len(set(b))==100 and set(a)==set(b) and a[20:]==b[20:]
        if rows[q]['fallback']:assert a==b
        assert all(set(run[q])==set(a) for run in runs.values())
    queries,judgments,_=read_inputs();judgments={q:judgments[q] for q in IDS}
    per,metrics={},{}
    for name,run in runs.items():
        per[name],macro=library_metrics(judgments,run)
        metrics[name]={label:macro[key] for label,key in LABELS.items()}
        with (OUT/(name.replace(' / ','_').replace(' + ','_').replace(' ','_')+'_rankings.tsv')).open('w') as f:
            writer=csv.writer(f,delimiter='\t');writer.writerow(['query_id','document_id','rank'])
            for q in IDS:
                writer.writerows((q,d,i) for i,d in enumerate(run[q],1))
    timings={'MiniLM':[rows[q]['baseline_seconds'] for q in IDS],
             'MiniLM + Haiku':[rows[q]['request_seconds'] for q in IDS],
             'Ettin-68M / BM25':[control[q]['request_seconds'] for q in IDS],
             'Ettin fusion + Nemotron':[old[q]['complete_request_seconds'] for q in IDS]}
    latency={name:dict(mean_seconds=mean(values),median_seconds=median(values),max_seconds=max(values),
                      historical=name=='Ettin fusion + Nemotron') for name,values in timings.items()}
    deltas={name:dict(mean_ndcg_delta=mean(per['MiniLM + Haiku'][q]['nDCG@10']-per[name][q]['nDCG@10'] for q in IDS),
                    wins=sum(per['MiniLM + Haiku'][q]['nDCG@10']>per[name][q]['nDCG@10']+1e-12 for q in IDS),
                    losses=sum(per['MiniLM + Haiku'][q]['nDCG@10']<per[name][q]['nDCG@10']-1e-12 for q in IDS))
            for name in runs if name!='MiniLM + Haiku'}
    attempts=json.loads((OUT/'attempts.json').read_text())
    usage={k:sum(a['usage'].get(k,0) for a in attempts) for k in ['input_tokens','output_tokens']}
    result=dict(query_ids=IDS,metrics=metrics,latency=latency,comparisons=deltas,
                generation_calls=data['generation_calls'],retries=sum(rows[q]['retried'] for q in IDS),
                fallbacks=sum(rows[q]['fallback'] for q in IDS),usage=usage,
                estimated_cost_usd=data['estimated_total_cost_usd'],reserved_usd=data['total_reserved_usd'],
                free_token_count_mean_seconds=mean(rows[q]['token_count_seconds'] for q in IDS),
                haiku_stage_mean_seconds=mean(rows[q]['haiku_stage_seconds'] for q in IDS),
                preparation_seconds=data['preparation_seconds'],
                scope='Five reused exploratory topics; historical Nemotron timing, all other timings fresh. Includes free token counting, excludes preparation and browser rendering. Different cascades, not an isolated LLM comparison. Cost estimated from reported tokens and frozen official prices, not an invoice.')
    write(OUT/'comparison.json',result);write(OUT/'evaluation.json',dict(per_query=per,metrics=metrics))
    fixture=json.loads((OUT/'candidates.json').read_text());examples=[]
    for q in IDS:
        papers={p['document_id']:p for p in fixture[q]['papers']}
        changed=[d for d in runs['MiniLM + Haiku'][q][:10] if runs['MiniLM'][q].index(d)!=runs['MiniLM + Haiku'][q].index(d)]
        examples.append(dict(query_id=q,query=fixture[q]['query'],metrics={n:per[n][q] for n in runs},
            papers=[dict(document_id=d,title=papers[d]['title'],judgment=judgments[q].get(d,'unjudged'),
                         minilm_rank=runs['MiniLM'][q].index(d)+1,haiku_rank=runs['MiniLM + Haiku'][q].index(d)+1)
                    for d in changed[:6]]))
    write(OUT/'examples.json',examples)
    protected=json.loads((OUT/'run_protected_before.json').read_text())
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in protected.items())
    from claude_credentials import load_key
    key=load_key().encode()
    assert not any(key in p.read_bytes() for p in OUT.rglob('*') if p.is_file())
    write(OUT/'verification.json',dict(existing_versions_unchanged=True,candidates_and_tail_preserved=True,
        supplied_metrics_cross_checked=True,fallbacks_included=True,no_key_in_artifacts=True,full50_not_run=True))
    lines=['# Five-query MiniLM + Haiku pilot','',result['scope'],'',
        '| Version | nDCG@10 | Recall@100 | MRR@10 | Mean complete seconds |','|---|---:|---:|---:|---:|']
    for name,m in metrics.items():
        lines.append(f"| {name} | {m['nDCG@10']:.4f} | {m['Recall@100']:.4f} | {m['MRR@10']:.4f} | {latency[name]['mean_seconds']:.3f} |")
    lines+=['',f"Haiku usage: {usage['input_tokens']} input / {usage['output_tokens']} output tokens; estimated total ${result['estimated_cost_usd']}. {result['generation_calls']} paid generations, {result['retries']} corrective retries, {result['fallbacks']} fallbacks. Application cap $0.10.",
        '',f"Free token-counter mean latency: {result['free_token_count_mean_seconds']:.3f}s. MiniLM preparation/warmup: {data['preparation_seconds']:.3f}s, excluded from request timings.",
        '', 'Haiku only reorders MiniLM’s top20; ranks21–100 stay unchanged. All methods share the same100 candidate papers, so Recall@100 cannot improve. Unjudged papers receive zero evaluation credit; this is not proof of scientific irrelevance.',
        '', 'Existing versions and Streamlit remain unchanged. No full50 run or model promotion is authorized by this pilot.',
        '', 'Cost source: https://platform.claude.com/docs/en/about-claude/pricing — Haiku5.5 input $0.10/M, output $0.50/M, no prompt caching. Console billing is authoritative.','']
    for e in examples:
        lines.extend([f"## Query {e['query_id']}: {e['query']}",'',f"nDCG@10 MiniLM {e['metrics']['MiniLM']['nDCG@10']:.4f} → Haiku {e['metrics']['MiniLM + Haiku']['nDCG@10']:.4f}",''])
        lines.extend(f"- Rank {p['minilm_rank']} → {p['haiku_rank']}; judgment {p['judgment']}: {p['title']} ({p['document_id']})" for p in e['papers'])
        lines.append('')
    (OUT/'REPORT.md').write_text('\n'.join(lines))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
