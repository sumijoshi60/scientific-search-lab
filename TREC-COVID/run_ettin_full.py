"""Three serial fresh full-query runs; inference never receives judgments."""
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

from ettin_quality_search import EttinQualitySearch
from quality_experiment_search import QualitySearch, ROOT
from weighted_quality_fusion import WeightedQualitySearch

OUT = ROOT/'results/ndcg_improvement/ettin32_full_v1'
PREVIOUS = ROOT/'results/ndcg_improvement'


def saved(path):
    rows = {}
    for r in csv.DictReader(path.open(),delimiter='\t'):
        rows.setdefault(r['query_id'],[]).append((r['document_id'],float(r['score'])))
    return rows


def main():
    if (OUT/'measurements.json').exists():
        raise FileExistsError('Completed full run already exists')
    protected = json.loads((OUT/'protected_before.json').read_text())
    for name,expected in protected.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=expected:
            raise ValueError('Protected file changed: '+name)
    queries = sorted([json.loads(line) for line in (ROOT/'data/raw/queries.jsonl').read_text().splitlines()],
                     key=lambda q:int(q['_id']))
    protocol = json.loads((OUT/'protocol.json').read_text())
    if [q['_id'] for q in queries]!=protocol['query_ids']:
        raise ValueError('Need exact 50 query IDs')
    candidates = json.loads((PREVIOUS/'candidate_pools.json').read_text())['pools']['new_lexical100']
    references = {
        'minilm':saved(PREVIOUS/'minilm_new_lexical100_mps/rankings.tsv'),
        'best_fusion':saved(PREVIOUS/'fusion_weights_v1/minilm_60/rankings.tsv')}
    results = {}
    for method in ['ettin','minilm','best_fusion']:
        folder = OUT/method
        folder.mkdir(exist_ok=False)
        engine = EttinQualitySearch() if method=='ettin' else QualitySearch() if method=='minilm' else WeightedQualitySearch()
        def search(query):
            if method=='ettin':return engine.search(query,10)
            if method=='minilm':return engine.search(query,'minilm',10)
            return engine.search(query,60,10)
        timings = []
        score_delta = 0.
        ranks = {}
        try:
            start = perf_counter()
            search('scientific coronavirus treatment')
            search('coronavirus origins and initial symptoms')
            preparation = perf_counter()-start
            for i,q in enumerate(queries,1):
                result = search(q['text'])
                ids = result['ranking_ids']
                if len(ids)!=100 or len(set(ids))!=100 or set(ids)!={d for d,_ in candidates[q['_id']]}:
                    raise ValueError('Candidate membership changed')
                if method in references:
                    wanted = references[method][q['_id']]
                    if ids!=[d for d,_ in wanted]:
                        raise ValueError('Control order changed: '+q['_id'])
                    delta = max(abs(a-b) for a,(_,b) in zip(result['ranking_scores'],wanted))
                    score_delta = max(score_delta,delta)
                    if delta>1e-12:raise ValueError('Control scores changed')
                ranks[q['_id']] = list(zip(ids,result['ranking_scores']))
                timings.append(dict(query_id=q['_id'],**{k:v for k,v in result.items()
                    if k.endswith('_seconds')}))
                if i%10==0:print(method,i,'/50',flush=True)
            with (folder/'rankings.tsv').open('w') as stream:
                writer = csv.writer(stream,delimiter='\t')
                writer.writerow(['query_id','document_id','rank','score'])
                for q,rows in ranks.items():
                    for rank,(doc,score) in enumerate(rows,1):writer.writerow([q,doc,rank,score])
            memory = engine.worker.stats()['memory'] if method=='ettin' else None
            results[method] = dict(queries=50,candidates_per_query=100,
                preparation_seconds=preparation,timings=timings,memory=memory,
                control_ids_order_scores_unchanged=method in references,
                maximum_control_score_delta=score_delta if method in references else None,
                timing_scope='Independent complete warmed engine requests; retrieval, PostgreSQL, IPC and reranking/fusion included. Preparation/browser rendering excluded.')
            (folder/'measurements.json').write_text(json.dumps(results[method],indent=2)+'\n')
            (OUT/'measurements.partial.json').write_text(json.dumps(results,indent=2)+'\n')
            print('Completed',method,'preparation seconds',round(preparation,2),flush=True)
        finally:
            engine.close()
    (OUT/'measurements.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    main()
