"""Separate fixed global fusion of BM25 with the resource-tested Ettin ranking."""
from time import perf_counter

from weighted_quality_fusion import weighted_rrf

PERCENTAGES = (50,60,75)


def apply_ettin_fusion(base,ettin_percent=50,top_k=10):
    if ettin_percent not in PERCENTAGES or not 1<=top_k<=100:
        raise ValueError('Choose a declared weight and 1–100 results')
    tick = perf_counter()
    rows = base['results']
    if len(rows)!=base['candidates']:
        raise ValueError('Need the complete candidate ranking')
    lexical = sorted(rows,key=lambda r:r['hybrid_rank'])
    if [r['hybrid_rank'] for r in lexical]!=list(range(1,len(rows)+1)):
        raise ValueError('Missing original BM25 ranks')
    fused = weighted_rrf([r['document_id'] for r in lexical],
                         [r['document_id'] for r in rows],ettin_percent)
    lookup = {r['document_id']:r for r in rows}
    results = [dict(lookup[d],rank=rank,ettin_score=lookup[d]['score'],score=score)
               for rank,(d,score) in enumerate(fused[:top_k],1)]
    result = dict(query=base['query'],method='bm25_ettin_fusion',ettin_percent=ettin_percent,
                  candidates=len(rows),results=results,ranking_ids=[d for d,_ in fused],
                  ranking_scores=[score for _,score in fused])
    result['fusion_seconds'] = perf_counter()-tick
    return result


class EttinFusionSearch:
    def __init__(self):
        from ettin_quality_search import EttinQualitySearch
        self.base = EttinQualitySearch()

    def search(self,query,ettin_percent=50,top_k=10):
        if ettin_percent not in PERCENTAGES or not 1<=top_k<=100:
            raise ValueError('Choose a declared weight and 1–100 results')
        tick = perf_counter()
        base = self.base.search(query,100)
        result = apply_ettin_fusion(base,ettin_percent,top_k)
        result.update(request_seconds=perf_counter()-tick,
            retrieval_and_lookup_seconds=base['retrieval_and_lookup_seconds'],
            reranking_seconds=base['reranking_seconds'])
        return result

    def close(self):
        self.base.close()
