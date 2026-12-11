"""Add the two evaluated Ettin routes without changing legacy search engines."""
from time import perf_counter

from streamlit_database_index_engine import DatabaseIndexSearch
from streamlit_search_modes import LABELS as LEGACY_LABELS
from streamlit_warm_engine import WARM_METHODS as LEGACY_WARM_METHODS,LOAD_QUERY,PRACTICE_QUERY
from persistent_neural_client import file_signature
from ettin_quality_search import EttinQualitySearch,ROOT
from ettin_rank_fusion import apply_ettin_fusion

ETTIN_METHODS = {'ettin','ettin_fusion75'}
LABELS = dict(LEGACY_LABELS)
LABELS.update({'Ettin-32M':'ettin',
               'Ettin-32M + BM25 fusion (75% / 25%)':'ettin_fusion75'})
WARM_METHODS = LEGACY_WARM_METHODS | ETTIN_METHODS


class EttinStreamlitSearch(DatabaseIndexSearch):
    def __init__(self):
        super().__init__()
        self.ettin_engine = None
        self.ettin_assets = None
        self.ettin_ready = None

    def _ensure_ettin(self):
        assets = file_signature([ROOT/n for n in [
            'ettin_reranker.py','ettin_model_worker.py','ettin_quality_search.py',
            'ettin_rank_fusion.py','quality_experiment_search.py','weighted_quality_fusion.py',
            'resource_pilots/ettin32/model_manifest.json',
            'results/ndcg_improvement/selected_lexical.joblib',
            'results/ndcg_improvement/lexical_summary.json']])
        if self.ettin_engine is None or assets!=self.ettin_assets:
            if self.ettin_engine is not None:self.ettin_engine.close()
            self.ettin_engine = EttinQualitySearch()
            self.ettin_assets = assets
            self.ettin_ready = None

    def _ready_key(self):
        worker = self.ettin_engine.worker
        process = worker.state.get('process')
        if process is None or process.poll() is not None:return None
        return (self.ettin_assets,process.pid,worker.state.get('revision'))

    @staticmethod
    def _papers(rows):
        result = []
        for row in rows:
            paper = dict(row)
            paper['bm25_rank'] = paper.pop('hybrid_rank')
            paper['bm25_score'] = paper.pop('hybrid_score')
            result.append(paper)
        return result

    def _ettin_search(self,name,query,top_k,compare):
        if not isinstance(query,str) or not query.strip():raise ValueError('Enter a scientific query')
        if not isinstance(top_k,int) or not 1<=top_k<=100:raise ValueError('Choose 1–100 results')
        started = perf_counter()
        with self.lock:
            self._ensure_ettin()
            base = self.ettin_engine.search(query.strip(),100)
            versions = {'ettin':dict(results=self._papers(base['results'][:top_k]),
                                     score_label='Ettin relevance logit')}
            if name=='ettin_fusion75' or compare:
                fused = apply_ettin_fusion(base,75,top_k)
                versions['ettin_fusion75'] = dict(results=self._papers(fused['results']),
                    score_label='Weighted RRF score')
            chosen = versions[name]
            result = dict(query=base['query'],model=name,**chosen,
                comparison_requested=compare,experimental=True,candidate_count=base['candidates'],
                paper_store='postgres',index_source='postgres',bm25_backend='multifield',
                latency_seconds=base['request_seconds'],rerank_latency_seconds=base['reranking_seconds'])
            if compare:result['comparisons'] = versions
            result['request_latency_seconds'] = perf_counter()-started
            return result

    def normal_search(self,name,query,top_k=10,use_inverted=True,use_postgres=True):
        if name not in ETTIN_METHODS:
            return super().normal_search(name,query,top_k,use_inverted,use_postgres)
        return self._ettin_search(name,query,top_k,False)

    def search(self,name,query,top_k,compare_versions=False,use_inverted=True,use_postgres=True):
        if name not in ETTIN_METHODS:
            return super().search(name,query,top_k,compare_versions,use_inverted,use_postgres)
        if top_k not in (5,10,20):raise ValueError('Choose 5,10 or20 results')
        if not isinstance(compare_versions,bool):raise ValueError('Comparison option must be true or false')
        return self._ettin_search(name,query,top_k,compare_versions)

    def prepare(self,name,use_inverted=True,use_postgres=True):
        if name not in ETTIN_METHODS:
            return super().prepare(name,use_inverted,use_postgres)
        with self.lock:
            self._ensure_ettin()
            key = self._ready_key()
            if key is not None and self.ettin_ready is not None and self.ettin_ready[0]==key:
                return dict(self.ettin_ready[1],method=name,performed=False)
            started = perf_counter()
            tick = perf_counter();self._ettin_search('ettin',LOAD_QUERY,10,False)
            load = perf_counter()-tick
            tick = perf_counter();self._ettin_search('ettin',PRACTICE_QUERY,10,False)
            warm = perf_counter()-tick
            key = self._ready_key()
            if key is None:raise ValueError('Ettin worker stopped during preparation')
            report = dict(status='ready',load_and_first_pass_seconds=load,extra_warmup_seconds=warm,
                preparation_seconds=perf_counter()-started,internal_requests=2,
                practice_results_discarded=True,index_source='postgres')
            self.ettin_ready = (key,report)
            return dict(report,method=name,performed=True)

    def close(self):
        if self.ettin_engine is not None:self.ettin_engine.close()
        super().close()
