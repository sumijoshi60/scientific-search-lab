"""Separate publication-unique BM25/MiniLM candidate route.

Original corpus IDs and texts remain intact. A prebuilt, judgment-independent
publication map only controls which matching records reach the reranker.
"""
from time import perf_counter

import joblib

from postgres_dataset import identity
from quality_experiment_search import QualitySearch, OUT


class PublicationDedupSearch(QualitySearch):
    def __init__(self, groups=None, minilm_batch_size=8):
        if groups is None:
            from publication_identity import PublicationGroups
            groups = PublicationGroups.load()
        super().__init__(minilm_batch_size=minilm_batch_size)
        self.groups = groups
        self._check_group_dataset()

    def _check_group_dataset(self):
        dataset = self.groups.manifest['dataset']
        for key in ('content_sha256', 'ordered_ids_sha256', 'documents'):
            if dataset.get(key) != self.dataset.get(key):
                raise ValueError('Publication groups do not match the frozen search corpus')

    def _annotate(self, paper):
        doc = paper['document_id']
        return dict(paper, publication_group=self.groups.group_for(doc),
                    publication_aliases=list(self.groups.aliases(doc)))

    def search(self, query, method='minilm', top_k=10):
        if method not in ('minilm', 'lexical') or not isinstance(query, str) or not query.strip():
            raise ValueError('Choose lexical or minilm and enter a scientific query')
        if type(top_k) is not int or not 1 <= top_k <= 100:
            raise ValueError('Choose 1–100 results')
        tick = perf_counter()
        self._check_group_dataset()
        if self.lexical is None:
            self.lexical = joblib.load(OUT/'selected_lexical.joblib', mmap_mode='r')
        query = query.strip()
        with self.records.snapshot() as version:
            if identity(version) != self.dataset:
                raise ValueError('Database changed since experiment fitting')
            pool = self.lexical.search(query, 1000)
            pairs = self.groups.unique_candidates(pool, limit=100)
            ids = [doc for doc, _ in pairs]
            papers = self.records.request('fetch', ids=ids)
            if len(papers) != len(ids) or [p['document_id'] for p in papers] != ids:
                raise ValueError('Database records do not match the selected unique candidates')
            candidates = [self._annotate(dict(p, rank=i, score=score))
                          for i, ((_, score), p) in enumerate(zip(pairs, papers), 1)]
        retrieval_seconds = perf_counter()-tick
        # The first matching/highest BM25-ranked record is retained. Its title,
        # abstract and original ID are never replaced by an out-of-pool alias.
        lookup = {p['document_id']: p for p in candidates}
        if method == 'lexical' or not candidates:
            ranked = candidates
            neural_trace = None
        else:
            neural = self.minilm.rerank(query, candidates)
            rows = neural['results']
            ranked_ids = [p['document_id'] for p in rows]
            if len(rows) != len(ids) or len(set(ranked_ids)) != len(ids) or set(ranked_ids) != set(ids):
                raise ValueError('MiniLM changed unique candidate identity')
            ranked = []
            for row in rows:
                original = lookup[row['document_id']]
                if row.get('title', '') != (original.get('title') or '') or row.get('text', '') != (original.get('text') or ''):
                    raise ValueError('MiniLM changed candidate text')
                ranked.append(self._annotate(dict(original, **row,
                    bm25_rank=original['rank'], bm25_score=original['score'])))
            neural_trace = neural.get('trace')
        groups = [p['publication_group'] for p in ranked]
        if len(groups) != len(set(groups)):
            raise ValueError('Duplicate publication reached the MiniLM result list')
        selected_ids = set(ids)
        consumed = max((i for i, (doc, _) in enumerate(pool, 1) if doc in selected_ids), default=0)
        trace = dict(group_map_revision=self.groups.revision, bm25_pool_count=len(pool),
            unique_publications_in_pool=len({self.groups.group_for(d) for d, _ in pool}),
            selected_candidates=len(candidates), candidates_requested=100,
            duplicate_records_skipped_before_cutoff=consumed-len(candidates),
            original_dataset_ids_retained=True, representative_policy='first_highest_BM25_ranked_matching_record',
            grouping_seconds_included_in_retrieval=True)
        result = dict(query=query, method='publication_unique_'+method, results=ranked[:top_k],
            ranking_ids=[p['document_id'] for p in ranked], ranking_scores=[p['score'] for p in ranked],
            bm25_ranking_ids=ids, bm25_results=candidates,
            stage_rankings={'bm25': ids, 'minilm': [p['document_id'] for p in ranked]} if method == 'minilm' else {'bm25': ids},
            request_seconds=perf_counter()-tick, retrieval_and_lookup_seconds=retrieval_seconds,
            candidates=len(candidates), dedup_trace=trace)
        if neural_trace is not None:
            result['minilm_trace'] = neural_trace
        return result
