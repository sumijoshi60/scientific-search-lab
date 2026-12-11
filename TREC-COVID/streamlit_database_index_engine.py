"""Active PostgreSQL-built search, with the original file-built paths preserved."""
from contextlib import contextmanager
from time import perf_counter

from postgres_dataset import identity
from postgres_corpus_client import CorpusClient
from postgres_neural_client import DatabaseNeural
from postgres_index_core import bundle,signature,PostgresBM25
from streamlit_postgres_engine import PostgresPipeline
from streamlit_search_modes import SearchModes
from streamlit_warm_engine import WARM_METHODS,LOAD_QUERY,PRACTICE_QUERY
from tinybert_streamlit import tinybert_signature


class DatabaseIndexSearch(PostgresPipeline):
    def __init__(self):
        super().__init__()
        self.file_neural=self.neural;self.database_neural=DatabaseNeural();self.neural=self.database_neural
        self.database_records=CorpusClient(timeout=60)
        self.database_active=False;self.database_index=None;self.database_index_key=None

    @contextmanager
    def _fallback(self):
        previous=self.neural;self.neural=self.file_neural
        try:yield
        finally:self.neural=previous

    @contextmanager
    def _database_snapshot(self):
        previous=(self.pg_active,self.database_active,self.record_worker)
        opened=False
        try:
            version=self.database_records.request('begin');opened=True
            if identity(version)!=bundle()['dataset']:
                raise ValueError('PostgreSQL paper version differs from the built indexes; rebuild before searching')
            self.pg_active=self.database_active=True;self.record_worker=self.database_records
            self.pg_version=tuple(sorted(identity(version).items()))
            key=('postgres-built',self.pg_version,self.database_records.state['process'].pid)
            if self.storage_cache_key!=key:self._clear_practice_results();self.storage_cache_key=key
            yield
        finally:
            self.pg_active,self.database_active,self.record_worker=previous
            if opened:self.last_record_stats=self.database_records.request('finish')

    def _load(self,name):
        if not self.database_active:return super()._load(name)
        if name!='bm25':raise ValueError('The database-built lexical route is BM25')
        self._verify_core();key=(signature('bm25'),self.pg_version)
        if self.database_index_key!=key:
            self.database_index=PostgresBM25(dict(self.pg_version));self.database_index_key=key
            self.model_loads['postgres_bm25_inverted']=self.model_loads.get('postgres_bm25_inverted',0)+1
        self.model=self.database_index;self.loaded_name='postgres_built_bm25'

    def _get_semantic(self,query):
        if not self.database_active:return super()._get_semantic(query)
        key=(query,signature('semantic'),self.pg_version)
        if key!=self.semantic_cache_key:
            self.semantic_cache=self.database_neural.semantic('trec',query,dict(self.pg_version));self.semantic_cache_key=key
        return self.semantic_cache

    def _tiny_key(self,query):return (query,signature(),tinybert_signature(),self.pg_version)

    def _normal_tinybert(self,query,top_k):
        if not self.database_active:return super()._normal_tinybert(query,top_k)
        key=self._tiny_key(query);cached=key==self.normal_tinybert_key
        if not cached:
            base=self._normal_hybrid(query,100);neural=self.database_neural.rerank(query,base['results'])
            seconds=neural['trace']['latency_ms']/1000
            self.normal_tinybert_result=dict(query=query,model='tinybert',results=neural['results'],
                latency_seconds=base['latency_seconds']+seconds,rerank_latency_seconds=seconds,
                rerank_trace=neural['trace'],hybrid_candidate_count=len(base['results']),
                candidate_counts=base['candidate_counts'],experimental=True,score_label='TinyBERT relevance logit')
            self.normal_tinybert_key=key
        result=dict(self.normal_tinybert_result,results=self.normal_tinybert_result['results'][:top_k],cached_measurements=cached)
        result['rank_movements']=[dict(document_id=d['document_id'],title=d['title'],hybrid_rank=d['hybrid_rank'],
            reranked_rank=d['rank'],change=d['hybrid_rank']-d['rank'],score=d['score'],
            paper_truncated=d['document_id'] in result['rerank_trace']['truncated_ids']) for d in self.normal_tinybert_result['results']]
        return result

    def normal_search(self,name,query,top_k=10,use_inverted=True,use_postgres=True):
        if not isinstance(use_postgres,bool) or not isinstance(use_inverted,bool):raise ValueError('Search options must be booleans')
        if not (use_postgres and (use_inverted or name=='semantic') and name in WARM_METHODS):
            with self.lock,self._fallback():return super().normal_search(name,query,top_k,use_inverted,use_postgres)
        tick=perf_counter()
        with self.lock:
            with self._database_snapshot():
                result=SearchModes.normal_search(self,name,query,top_k)
                result['results']=self._hydrate(result['results'])
            result.update(paper_store='postgres',index_source='postgres',record_lookup=dict(self.last_record_stats),
                bm25_backend='inverted' if name!='semantic' else None,request_latency_seconds=perf_counter()-tick)
            return result

    def _database_ready_key(self,name):
        parts=[signature(),self.storage_cache_key]
        if name in {'semantic','hybrid','tinybert'}:
            process=self.database_neural.state.get('process')
            if process is None or process.poll() is not None or self.database_neural.state.get('revision')!=self.database_neural.revision():return None
            parts.extend([process.pid,self.database_neural.revision()])
        if name=='tinybert':parts.append(tinybert_signature())
        return tuple(parts)

    def prepare(self,name,use_inverted=True,use_postgres=True):
        if not isinstance(use_postgres,bool) or not isinstance(use_inverted,bool):raise ValueError('Search options must be booleans')
        if not (use_postgres and (use_inverted or name=='semantic') and name in WARM_METHODS):
            with self.lock,self._fallback():return super().prepare(name,use_inverted,use_postgres)
        tick=perf_counter()
        with self.lock:
            slot=('database-built',name)
            with self._database_snapshot():key=self._database_ready_key(name)
            prior=self.prepared.get(slot)
            if key is not None and prior is not None and prior[0]==key:return dict(prior[1],performed=False)
            self.prepared.pop(slot,None);self._clear_practice_results()
            try:
                start=perf_counter();self.normal_search(name,LOAD_QUERY,100);load=perf_counter()-start
                start=perf_counter();self.normal_search(name,PRACTICE_QUERY,100);warm=perf_counter()-start
            finally:self._clear_practice_results()
            with self._database_snapshot():key=self._database_ready_key(name)
            if key is None:raise ValueError('Database search worker stopped during preparation')
            report=dict(method=name,status='ready',load_and_first_pass_seconds=load,extra_warmup_seconds=warm,
                preparation_seconds=perf_counter()-tick,internal_requests=2,practice_results_discarded=True,index_source='postgres')
            self.prepared[slot]=(key,report);return dict(report,performed=True)

    def search(self,name,query,top_k,compare_versions=False,use_inverted=True,use_postgres=True):
        if compare_versions:
            with self.lock,self._fallback():return super().search(name,query,top_k,compare_versions,use_inverted,use_postgres)
        return super().search(name,query,top_k,compare_versions,use_inverted,use_postgres)

    def close(self):
        self.database_records.close();self.database_neural.close();self.file_neural.close();self.record_worker.close()
