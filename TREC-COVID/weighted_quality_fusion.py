"""Separate global fusion weights; no changes to frozen model or app code."""
from time import perf_counter


PERCENTAGES = (50, 60, 75, 90)


def weighted_rrf(bm25_ids, minilm_ids, minilm_percent=50, k=60, top_k=100):
    """Fuse the same candidate set, retaining exact original scores at 50/50."""
    if (not isinstance(minilm_percent, int) or not 0 <= minilm_percent <= 100
            or k < 0 or top_k < 1):
        raise ValueError('Invalid global fusion parameters')
    if (len(set(bm25_ids)) != len(bm25_ids)
            or len(set(minilm_ids)) != len(minilm_ids)
            or set(bm25_ids) != set(minilm_ids)):
        raise ValueError('Require identical unique candidate sets')
    weights = ((100-minilm_percent)/50, minilm_percent/50)
    scores = {}
    for ids, weight in zip((bm25_ids, minilm_ids), weights):
        for rank, doc in enumerate(ids, 1):
            scores[doc] = scores.get(doc, 0.) + weight * (1./(k+rank))
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]


def apply_weight(minilm_result, minilm_percent=50, top_k=10):
    """Use the lexical provenance already returned by the unchanged reranker."""
    if not 1 <= top_k <= 100:
        raise ValueError('Choose 1–100 results')
    tick = perf_counter()
    rows = minilm_result['results']
    # QualitySearch is called with top_k=100 so all candidates are available.
    if len(rows) != minilm_result['candidates']:
        raise ValueError('Need every reranked candidate, not just displayed results')
    by_lexical = sorted(rows, key=lambda row: row['hybrid_rank'])
    ranks = [row['hybrid_rank'] for row in by_lexical]
    if ranks != list(range(1, len(rows)+1)):
        raise ValueError('Missing original lexical rank')
    bm25_ids = [row['document_id'] for row in by_lexical]
    minilm_ids = [row['document_id'] for row in rows]
    fused = weighted_rrf(bm25_ids, minilm_ids, minilm_percent)
    lookup = {row['document_id']: row for row in rows}
    displayed = [dict(lookup[doc], rank=i, minilm_score=lookup[doc]['score'], score=score)
                 for i, (doc, score) in enumerate(fused[:top_k], 1)]
    result = dict(query=minilm_result['query'], method='weighted_minilm_fusion',
                  minilm_percent=minilm_percent, results=displayed,
                  ranking_ids=[doc for doc, _ in fused],
                  ranking_scores=[score for _, score in fused], candidates=len(rows))
    result['fusion_seconds'] = perf_counter()-tick
    return result


class WeightedQualitySearch:
    """Serial experimental engine; the existing Streamlit defaults stay intact."""
    def __init__(self):
        from quality_experiment_search import QualitySearch
        self.base = QualitySearch()

    def search(self, query, minilm_percent=50, top_k=10):
        if minilm_percent not in PERCENTAGES or not 1 <= top_k <= 100:
            raise ValueError('Choose a declared percentage and 1–100 results')
        tick = perf_counter()
        base = self.base.search(query, 'minilm', 100)
        result = apply_weight(base, minilm_percent, top_k)
        result['request_seconds'] = perf_counter()-tick
        result['retrieval_and_lookup_seconds'] = base['retrieval_and_lookup_seconds']
        return result

    def close(self):
        self.base.close()
