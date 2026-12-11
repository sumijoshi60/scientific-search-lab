"""Four independent serial full-query runs; inference receives no judgments."""
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

from quality_experiment_search import ROOT
from ettin_quality_search import EttinQualitySearch
from ettin_rank_fusion import EttinFusionSearch
from ettin_context_search import EttinContextSearch

BASE = ROOT/'results/ndcg_improvement'
OUT = BASE/'ettin_context_full_v1'


def read(path):
    result = {}
    with path.open() as stream:
        for r in csv.DictReader(stream,delimiter='\t'):
            result.setdefault(r['query_id'],[]).append((r['document_id'],float(r['score'])))
    return result


def main():
    if (OUT/'measurements.json').exists():raise FileExistsError('Full comparison already run')
    protocol = json.loads((OUT/'protocol.json').read_text())
    preflight = json.loads((OUT/'preflight.json').read_text())
    for path,expected in json.loads((OUT/'protected_before.json').read_text()).items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:
            raise ValueError('Protected artifact changed: '+path)
    source = BASE/'candidate_pools.json'
    if hashlib.sha256(source.read_bytes()).hexdigest()!=preflight['source_payload_sha256']:
        raise ValueError('Candidate fixture changed after preflight')
    payload = json.loads(source.read_text())
    queries = sorted([json.loads(line) for line in (ROOT/'data/raw/queries.jsonl').read_text().splitlines()],key=lambda q:int(q['_id']))
    if [q['_id'] for q in queries]!=protocol['query_ids']:raise ValueError('Incorrect query set')
    references = {'ettin512':read(BASE/'ettin32_full_v1/ettin/rankings.tsv'),
                  'ettin_fusion75':read(BASE/'ettin_fusion_v1/ettin_75/rankings.tsv')}
    report = {}
    for method in protocol['run_order']:
        folder = OUT/method
        folder.mkdir(exist_ok=False)
        engine = (EttinQualitySearch() if method=='ettin512' else
                  EttinFusionSearch() if method=='ettin_fusion75' else EttinContextSearch(method))
        def search(query):
            return engine.search(query,75,10) if method=='ettin_fusion75' else engine.search(query,10)
        timings,runs = [],{}
        delta = 0.
        try:
            tick = perf_counter()
            search('scientific coronavirus treatment')
            search('coronavirus origins and initial symptoms')
            preparation = perf_counter()-tick
            for i,q in enumerate(queries,1):
                result = search(q['text'])
                ids = result['ranking_ids']
                expected_ids = {doc for doc,_ in payload['pools']['new_lexical100'][q['_id']]}
                if len(ids)!=100 or len(set(ids))!=100 or set(ids)!=expected_ids:
                    raise ValueError('Candidate membership changed')
                if method in references:
                    wanted = references[method][q['_id']]
                    if ids!=[doc for doc,_ in wanted]:raise ValueError('Control order changed')
                    delta = max(delta,max(abs(a-b) for a,(_,b) in zip(result['ranking_scores'],wanted)))
                    if delta>1e-12:raise ValueError('Control scores changed')
                runs[q['_id']] = list(zip(ids,result['ranking_scores']))
                row = dict(query_id=q['_id'],**{k:v for k,v in result.items() if k.endswith('_seconds')})
                if 'trace' in result:
                    row['trace'] = result['trace']
                    if method=='passages512':
                        for paper in payload['pools']['new_lexical100'][q['_id']]:
                            doc = paper[0]
                            if result['trace']['passage_spans'][doc]!=preflight['queries'][q['_id']]['papers'][doc]['spans']:
                                raise ValueError('Live text coverage differs from preflight')
                timings.append(row)
                if i%10==0:print(method,i,'/50',flush=True)
            with (folder/'rankings.tsv').open('w') as stream:
                writer = csv.writer(stream,delimiter='\t')
                writer.writerow(['query_id','document_id','rank','score'])
                for q,rows in runs.items():
                    for rank,(doc,score) in enumerate(rows,1):writer.writerow([q,doc,rank,score])
            memory = engine.base.worker.stats()['memory'] if method=='ettin_fusion75' else engine.worker.stats()['memory']
            report[method] = dict(queries=50,preparation_seconds=preparation,timings=timings,memory=memory,
                control_matches_saved=method in references,max_control_score_delta=delta if method in references else None,
                timing_scope=protocol['latency'])
            (folder/'measurements.json').write_text(json.dumps(report[method],indent=2)+'\n')
            (OUT/'measurements.partial.json').write_text(json.dumps(report,indent=2)+'\n')
            print('Completed',method,'preparation',round(preparation,2),'seconds',flush=True)
        finally:
            engine.close()
    (OUT/'measurements.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
