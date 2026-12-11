"""Evaluate frozen OR, AND and BM25 rankings with the established metric library."""
import csv
import json
import math
from pathlib import Path
import statistics

from evaluation_support import read_inputs,library_metrics,LABELS

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results/postgres_full'
METHODS=['pg_or','pg_and','bm25_inverted']

def write(name,data):(OUT/name).write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')

if __name__=='__main__':
    queries,judgments,skipped=read_inputs()
    ids=set()
    with (ROOT/'data/raw/corpus.jsonl').open() as f:
        for line in f:ids.add(json.loads(line)['_id'])
    assert len(ids)==171332 and all(set(d)<=ids for d in judgments.values())
    result={};all_per_query={}
    for method in METHODS:
        folder=OUT/method;ranked=json.loads((folder/'rankings.json').read_text())
        retrieval=json.loads((folder/'retrieval.json').read_text())
        assert set(ranked)=={q['_id'] for q in queries}
        for rows in ranked.values():
            assert len(rows)<=100 and len({d for d,s in rows})==len(rows)
            assert all(d in ids for d,s in rows)
        per,means=library_metrics(judgments,{qid:[d for d,s in rows] for qid,rows in ranked.items()})
        metrics={name:means[key] for name,key in LABELS.items()}
        if method=='bm25_inverted':
            old=json.loads((ROOT/'results/exploratory/bm25/summary.json').read_text())['metrics']
            assert all(math.isclose(metrics[k],old[k],rel_tol=1e-12,abs_tol=1e-12) for k in metrics)
        plans=json.loads((folder/'server_plans.json').read_text()) if method.startswith('pg_') else []
        candidates={p['query_id']:p['candidates'] for p in plans}
        rows=[]
        for q in queries:
            qid=q['_id'];docs=[d for d,s in ranked[qid]];relevant={d for d,g in judgments[qid].items() if g>=1}
            timing=[r['client_ms'] for r in retrieval['timing_records'] if r['query_id']==qid]
            row=dict(query_id=qid,text=q['text'],**{name:per[qid][key] for name,key in LABELS.items()},
                returned=len(docs),candidates=candidates.get(qid),relevant_found_top10=len(set(docs[:10])&relevant),
                relevant_found_top100=len(set(docs)&relevant),unjudged_top10=sum(d not in judgments[qid] for d in docs[:10]),
                first_relevant_rank=next((i for i,d in enumerate(docs,1) if d in relevant),None),
                median_client_ms=statistics.median(timing))
            rows.append(row)
        with (folder/'per_query.tsv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
        summary=dict(method=method,metrics=metrics,queries=50,corpus_documents=len(ids),ranking_rows=sum(map(len,ranked.values())),
            queries_with_no_results=sum(not docs for docs in ranked.values()),queries_returning_under_100=sum(len(docs)<100 for docs in ranked.values()),
            queries_without_relevant_top10=sum(r['relevant_found_top10']==0 for r in rows),
            client_latency=retrieval['client_latency'],server_execution_latency=retrieval['server_execution_latency'],
            evaluator='Existing ir_measures pytrec_eval nDCG/Recall and msmarco RR; library/direct arithmetic checks passed',
            ignored_minus1_assessments=len(skipped),ranking_stable_all_rounds=True)
        write(method+'/summary.json',summary);result[method]=summary;all_per_query[method]={r['query_id']:r for r in rows}
        print(method,json.dumps(metrics),'median ms',retrieval['client_latency']['median_ms'],flush=True)
    comparisons={}
    for method in ['pg_or','pg_and']:
        deltas=[]
        for q in queries:
            qid=q['_id'];a=all_per_query[method][qid];b=all_per_query['bm25_inverted'][qid]
            deltas.append(dict(query_id=qid,text=q['text'],ndcg_delta=a['nDCG@10']-b['nDCG@10']))
        comparisons[method]=dict(metric_deltas={k:result[method]['metrics'][k]-result['bm25_inverted']['metrics'][k] for k in LABELS},
            ndcg_wins=sum(d['ndcg_delta']>1e-12 for d in deltas),ndcg_ties=sum(abs(d['ndcg_delta'])<=1e-12 for d in deltas),
            ndcg_losses=sum(d['ndcg_delta']< -1e-12 for d in deltas),
            largest_ndcg_gains=sorted(deltas,key=lambda d:d['ndcg_delta'],reverse=True)[:3],
            largest_ndcg_drops=sorted(deltas,key=lambda d:d['ndcg_delta'])[:3])
    write('evaluation.json',dict(methods=result,versus_bm25=comparisons,per_query=all_per_query,
        quality_limit='Reused official topics; exploratory backend/configuration comparison, not an independent final test. No post-result tuning.'))
