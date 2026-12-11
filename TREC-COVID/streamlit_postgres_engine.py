"""PostgreSQL paper storage around the unchanged normal-search algorithms.

Only ID postings and model assets stay local. Hybrid candidate text is fetched
before TinyBERT runs. Original file-backed search and Compare remain available.
"""
from contextlib import contextmanager
import hashlib
import json
from time import perf_counter

from inverted_bm25 import InvertedBM25, INDEX, index_signature
from postgres_record_client import RecordWorker
from semantic_core import ROOT
from streamlit_warm_engine import WarmSearch, WARM_METHODS
from tfidf_pipeline import select_scores


class IdOnlyBM25(InvertedBM25):
    def search(self, query, top_k=100):
        ranked = select_scores(self.get_scores(self.analyzer(query)), self.ids, top_k)
        return [dict(rank=i,document_id=self.ids[row],score=s) for i,(row,s) in enumerate(ranked,1)]


class PostgresPipeline(WarmSearch):
    def __init__(self):
        super().__init__()
        self.record_worker = RecordWorker(timeout=30)
        self.pg_active = False
        self.pg_version = None
        self.pg_index = None
        self.pg_index_signature = None
        self.storage_cache_key = None

    @contextmanager
    def _storage(self, enabled):
        previous = self.pg_active
        self.pg_active = enabled
        opened = False
        try:
            if enabled:
                version = self.record_worker.request('begin'); opened = True
                expected = json.loads((INDEX/'manifest.json').read_text())
                if version['corpus_sha256'] != expected['corpus_sha256']:
                    raise ValueError('PostgreSQL corpus and frozen indexes differ')
                self.pg_version = tuple(sorted(version.items()))
                process = self.record_worker.state['process']
                key = ('postgres',self.pg_version,process.pid)
            else:
                key = ('files',)
            if self.storage_cache_key != key:
                self._clear_practice_results()
                self.storage_cache_key = key
            yield
        finally:
            self.pg_active = previous
            if opened:
                # Release the read snapshot after each request, including failures.
                self.last_record_stats = self.record_worker.request('finish')

    def _load(self, name):
        if not (self.pg_active and self.index_active and name == 'bm25'):
            return super()._load(name)
        self._verify_core()
        signature = (index_signature(),self.pg_version)
        if signature != self.pg_index_signature:
            ids = json.loads((INDEX/'document_ids.json').read_text())
            expected = dict(self.pg_version)['ordered_ids_sha256']
            actual = hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()
            if actual != expected:
                raise ValueError('PostgreSQL and index paper IDs are misaligned')
            # Constructor validates the frozen index; it needs IDs, not paper text.
            self.pg_index = IdOnlyBM25(({'_id':d} for d in ids))
            self.pg_index_signature = signature
            self.model_loads['postgres_bm25_inverted'] = self.model_loads.get('postgres_bm25_inverted',0)+1
        self.model = self.pg_index; self.loaded_name = 'bm25_inverted'

    def _records(self):
        if self.pg_active:
            return None  # _assemble fetches just the requested IDs below.
        return super()._records()

    def _hydrate(self, rows):
        records = self.record_worker.request('fetch',ids=[d['document_id'] for d in rows])
        return [dict(row,**paper) for row,paper in zip(rows,records)]

    def _assemble(self, rows, papers):
        if not self.pg_active:
            return super()._assemble(rows,papers)
        return self._hydrate([dict(rank=i,document_id=d,score=s) for i,(d,s) in enumerate(rows,1)])

    def _readiness_key(self, name, use_inverted):
        key = super()._readiness_key(name,use_inverted)
        return None if key is None else (key,self.storage_cache_key)

    def prepare(self, name, use_inverted=True, use_postgres=True):
        if not isinstance(use_postgres,bool):
            raise ValueError('Storage option must be true or false')
        enabled = use_postgres and name in WARM_METHODS
        with self.lock, self._storage(enabled):
            return super().prepare(name,use_inverted)

    def normal_search(self, name, query, top_k=10, use_inverted=True, use_postgres=True):
        if not isinstance(use_postgres,bool):
            raise ValueError('Storage option must be true or false')
        tick = perf_counter()
        enabled = use_postgres and name in WARM_METHODS
        with self.lock:
            with self._storage(enabled):
                result = super().normal_search(name,query,top_k,use_inverted)
                if enabled:
                    result['results'] = self._hydrate(result['results'])
            result['paper_store'] = 'postgres' if enabled else 'files'
            if enabled:
                result['record_lookup'] = dict(self.last_record_stats)
            result['request_latency_seconds'] = perf_counter()-tick
            return result

    def search(self, name, query, top_k, compare_versions=False, use_inverted=True, use_postgres=True):
        if not isinstance(use_postgres,bool):
            raise ValueError('Storage option must be true or false')
        if top_k not in (5,10,20) or not isinstance(compare_versions,bool):
            raise ValueError('Choose 5, 10 or 20 results and a boolean comparison option')
        if not compare_versions:
            return self.normal_search(name,query,top_k,use_inverted,use_postgres)
        with self.lock:
            # Compare has its own caches. Do not evict a ready normal ranking.
            previous = self.pg_active
            self.pg_active = False
            try:
                result = super().search(name,query,top_k,True,use_inverted)
                result['paper_store'] = 'files'
                return result
            finally:
                self.pg_active = previous

    def close(self):
        self.record_worker.close()
        super().close()
