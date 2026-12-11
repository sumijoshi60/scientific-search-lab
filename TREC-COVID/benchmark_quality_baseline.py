"""Fresh unchanged baseline timings in the same experiment phase."""
import json
import numpy as np
from postgres_dataset import ROOT
from streamlit_database_index_engine import DatabaseIndexSearch

OUT=ROOT/'results/ndcg_improvement'


if __name__=='__main__':
    target=OUT/'baseline_live.json'
    if target.exists():raise FileExistsError('Baseline live audit already exists')
    queries=json.loads((ROOT/'results/semantic_hybrid/queries.json').read_text())
    engine=DatabaseIndexSearch();times=[]
    try:
        preparation=engine.prepare('tinybert')
        for i,q in enumerate(queries,1):
            result=engine.search('tinybert',q['text'],10)
            times.append(result['request_latency_seconds']*1000)
            if i%10==0:print('Unchanged baseline',i,'/50',flush=True)
        report=dict(method='Original hybrid + TinyBERT',queries=50,preparation=preparation,
            latency_ms=dict(median=float(np.median(times)),p95=float(np.percentile(times,95)),maximum=max(times),
                over_1500=sum(t>1500 for t in times)),query_timings_ms=times,
            timing='Complete warmed top-10 engine requests; preparation and browser rendering excluded')
        target.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report['latency_ms']),flush=True)
    finally:engine.close()
