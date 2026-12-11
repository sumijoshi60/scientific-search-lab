"""Full-corpus quality equivalence and warmed normal-request timing, both stores.

Run one storage mode per process, sequentially, to avoid competing model workers.
Top-10 requests are timed; separate top-100 requests verify Recall@100 as well.
"""
import argparse
import csv
import json
from time import perf_counter

import numpy as np
from evaluation_support import ROOT,read_inputs,library_metrics,LABELS
from streamlit_postgres_engine import PostgresPipeline

OUT = ROOT/'results/postgres_storage'
FOLDERS = dict(bm25='semantic_hybrid/bm25_control',semantic='semantic_hybrid/semantic',
               hybrid='semantic_hybrid/hybrid',tinybert='tinybert_rerank/reranked')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--store',choices=['postgres','files'],required=True)
    args=parser.parse_args();pg=args.store=='postgres'
    queries,judgments,_=read_inputs()
    engine=PostgresPipeline();report={};started=perf_counter()
    try:
        for name,folder in FOLDERS.items():
            expected={}
            for row in csv.DictReader((ROOT/'results'/folder/'rankings.tsv').open(),delimiter='\t'):
                expected.setdefault(row['query_id'],[]).append((row['document_id'],float(row['score'])))
            preparation=engine.prepare(name,use_postgres=pg)
            timings=[];rankings={};max_delta=0.
            for i,q in enumerate(queries,1):
                # A different query follows the discarded internal warm-up.
                result=engine.search(name,q['text'],10,use_postgres=pg)
                timings.append(dict(query_id=q['_id'],seconds=result['request_latency_seconds'],
                                    record_lookup=result.get('record_lookup')))
                full=engine.normal_search(name,q['text'],100,use_postgres=pg)
                actual=full['results'];saved=expected[q['_id']]
                assert [d['document_id'] for d in actual]==[d for d,s in saved],(name,q['_id'],'IDs/order differ')
                delta=max((abs(d['score']-s) for d,(_,s) in zip(actual,saved)),default=0.)
                assert delta<=1e-10,(name,q['_id'],delta)
                assert result['results']==actual[:10],(name,q['_id'],'displayed results differ')
                max_delta=max(max_delta,delta)
                rankings[q['_id']]=[d['document_id'] for d in actual]
                if pg:
                    assert all('metadata' in d for d in actual)
                    assert engine.documents is None,'PG/indexed path loaded a full file corpus'
                if i%10==0:print(args.store,name,i,'/ 50 verified',flush=True)
            per,means=library_metrics(judgments,rankings)
            times=[r['seconds']*1000 for r in timings]
            lookups=[r['record_lookup']['sql_seconds']*1000 for r in timings] if pg else []
            report[name]=dict(preparation=preparation,queries=50,top_100_order_unchanged=True,
                max_absolute_score_delta=max_delta,metrics={n:means[k] for n,k in LABELS.items()},
                normal_top10_request_ms=dict(median=float(np.median(times)),p95=float(np.percentile(times,95)),
                    maximum=max(times),over_1500=sum(t>1500 for t in times)),
                sql_lookup_ms=dict(median=float(np.median(lookups)),maximum=max(lookups)) if pg else None,
                timings=timings)
            (OUT/(args.store+'_verification.json')).write_text(json.dumps(report,indent=2)+'\n')
            print(args.store,name,report[name]['normal_top10_request_ms'],flush=True)
        stats=engine.neural.stats()
        assert stats['loads']==dict(encoder=1,reranker=1,indexes=dict(trec=1)),stats
        assert set(engine.model_loads.values())=={1},engine.model_loads
        (OUT/(args.store+'_lifecycle.json')).write_text(json.dumps(dict(worker=stats,model_loads=engine.model_loads,
            full_file_corpus_loaded=engine.documents is not None,seconds=perf_counter()-started),indent=2)+'\n')
    finally:
        engine.close()


if __name__=='__main__':main()
