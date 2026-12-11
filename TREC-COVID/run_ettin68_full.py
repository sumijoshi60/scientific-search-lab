"""Two serial live50-query runs; fixed fusion shares each actual neural pass."""
import csv
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

from ettin_quality_search import EttinQualitySearch
from ettin68_quality_search import Ettin68QualitySearch
from ettin_rank_fusion import apply_ettin_fusion
from quality_experiment_search import ROOT
from run_ettin_context_full import read

BASE = ROOT/'results/ndcg_improvement'
OUT = BASE/'ettin68_full_v1'


def write_rankings(path,runs):
    with path.open('w') as stream:
        writer = csv.writer(stream,delimiter='\t')
        writer.writerow(['query_id','document_id','rank','score'])
        for q,rows in runs.items():
            for rank,(doc,score) in enumerate(rows,1):
                writer.writerow([q,doc,rank,score])


def main():
    if (OUT/'measurements.json').exists():
        raise FileExistsError('Completed run already exists')
    protocol = json.loads((OUT/'protocol.json').read_text())
    for path,expected in json.loads((OUT/'protected_before.json').read_text()).items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:
            raise ValueError('Protected file changed: '+path)
    queries = sorted([json.loads(line) for line in (ROOT/'data/raw/queries.jsonl').read_text().splitlines()],
                     key=lambda q:int(q['_id']))
    if [q['_id'] for q in queries]!=protocol['query_ids']:
        raise ValueError('Incorrect query set')
    payload = json.loads((BASE/'candidate_pools.json').read_text())
    references = {'ettin32':read(BASE/'ettin32_full_v1/ettin/rankings.tsv'),
                  'ettin32_fusion75':read(BASE/'ettin_fusion_v1/ettin_75/rankings.tsv')}
    measurements = {}
    for name in protocol['run_order']:
        names = [name,name+'_fusion75']
        folders = {n:OUT/n for n in names}
        for folder in folders.values():
            folder.mkdir(exist_ok=False)
        engine = EttinQualitySearch() if name=='ettin32' else Ettin68QualitySearch()
        timings = {n:[] for n in names}
        runs = {n:{} for n in names}
        try:
            tick = perf_counter()
            engine.search('scientific coronavirus treatment',100)
            engine.search('coronavirus origins and initial symptoms',100)
            preparation = perf_counter()-tick
            for i,q in enumerate(queries,1):
                tick = perf_counter()
                result = engine.search(q['text'],100)
                standalone_seconds = perf_counter()-tick
                fusion = apply_ettin_fusion(result,75,100)
                fusion_seconds = perf_counter()-tick
                expected_ids = {d for d,_ in payload['pools']['new_lexical100'][q['_id']]}
                for n,res,total in [(name,result,standalone_seconds),(names[1],fusion,fusion_seconds)]:
                    ids,scores = res['ranking_ids'],res['ranking_scores']
                    if len(ids)!=100 or len(set(ids))!=100 or set(ids)!=expected_ids or not all(math.isfinite(s) for s in scores):
                        raise ValueError('Invalid candidate IDs/scores')
                    if n in references:
                        wanted = references[n][q['_id']]
                        if ids!=[d for d,_ in wanted] or max(abs(a-b) for a,(_,b) in zip(scores,wanted))>1e-12:
                            raise ValueError('Saved32 control order/scores changed: '+q['_id'])
                    runs[n][q['_id']] = list(zip(ids,scores))
                    timings[n].append(dict(query_id=q['_id'],request_seconds=total,
                        retrieval_and_lookup_seconds=result['retrieval_and_lookup_seconds'],
                        reranking_seconds=result['reranking_seconds'],
                        neural_ipc_seconds=result['neural_ipc_seconds'],
                        fusion_seconds=fusion['fusion_seconds'] if n!=name else 0.0))
                (OUT/(name+'.partial.json')).write_text(json.dumps(dict(timings=timings,rankings=runs),indent=2)+'\n')
                if i%5==0:
                    print(name,i,'/50; last request',round(standalone_seconds,3),'seconds',flush=True)
            memory = engine.worker.stats()['memory']
            for n in names:
                write_rankings(folders[n]/'rankings.tsv',runs[n])
                measurements[n] = dict(queries=50,preparation_seconds=preparation,timings=timings[n],
                    memory=memory,control_matches_saved=n in references,
                    max_control_score_delta=0.0 if n in references else None,
                    timing_scope=protocol['latency'])
                (folders[n]/'measurements.json').write_text(json.dumps(measurements[n],indent=2)+'\n')
            (OUT/'measurements.partial.json').write_text(json.dumps(measurements,indent=2)+'\n')
            print('Completed',name,'and fixed fusion; preparation',round(preparation,2),flush=True)
        finally:
            engine.close()
    (OUT/'measurements.json').write_text(json.dumps(measurements,indent=2)+'\n')


if __name__=='__main__':
    main()
