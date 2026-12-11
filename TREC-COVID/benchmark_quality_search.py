"""Fresh end-to-end requests for the fast and high-quality experimental routes."""
import csv
import json
from time import perf_counter

import numpy as np
from quality_experiment_search import QualitySearch,METHODS,OUT
from evaluation_support import read_inputs,library_metrics,LABELS


def expected(name):
    rows={}
    for r in csv.DictReader((OUT/name/'rankings.tsv').open(),delimiter='\t'):
        if int(r['rank'])<=100:rows.setdefault(r['query_id'],[]).append((r['document_id'],float(r['score'])))
    return rows


def main():
    target=OUT/'live_benchmark.json'
    if target.exists():raise FileExistsError('Live benchmark already exists')
    queries,judgments,_=read_inputs();report={}
    for method in ['lexical','tinybert','fusion']:
        engine=QualitySearch();saved=expected(METHODS[method]);times=[];lookup=[];runs={};max_delta=0.;changed=0
        try:
            tick=perf_counter()
            engine.search('scientific coronavirus treatment',method,10)
            engine.search('coronavirus origins and initial symptoms',method,10)
            preparation=perf_counter()-tick
            for i,q in enumerate(queries,1):
                result=engine.search(q['text'],method,10)
                times.append(result['request_seconds']*1000);lookup.append(result['retrieval_and_lookup_seconds']*1000)
                actual=result['ranking_ids'];expected_ids=[d for d,s in saved[q['_id']]]
                if actual!=expected_ids:changed+=1
                else:max_delta=max(max_delta,max(abs(a-s) for a,(_,s) in zip(result['ranking_scores'],saved[q['_id']])) if actual else 0.)
                runs[q['_id']]=actual
                if i%10==0:print('Live',method,i,'/50',flush=True)
            per,means=library_metrics(judgments,runs)
            metrics={n:means[k] for n,k in LABELS.items()}
            report[method]=dict(metrics=metrics,preparation_seconds=preparation,queries=50,
                latency_ms=dict(median=float(np.median(times)),p95=float(np.percentile(times,95)),maximum=max(times),
                    over_1500=sum(t>1500 for t in times)),
                retrieval_and_lookup_median_ms=float(np.median(lookup)),ranking_order_changes_vs_saved=changed,
                max_score_delta_on_matching_rankings=max_delta,query_timings_ms=times,
                timing='Complete warmed top-10 engine request; retrieval, PostgreSQL, IPC, reranking and fusion included. Preparation/browser rendering excluded.')
            (OUT/('live_'+method+'_rankings.json')).write_text(json.dumps(runs)+'\n')
            target.write_text(json.dumps(report,indent=2)+'\n')
            print(method,metrics,report[method]['latency_ms'],flush=True)
        finally:engine.close()


if __name__=='__main__':main()
