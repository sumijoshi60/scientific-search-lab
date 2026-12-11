"""Add the evaluated BM25/MiniLM/Haiku cascade without changing prior routes."""
from time import perf_counter

from haiku_live_client import HaikuLiveClient,HaikuUnavailable
from quality_experiment_search import QualitySearch,ROOT
from persistent_neural_client import file_signature
from streamlit_nemotron_engine import NemotronStreamlitSearch,ETTIN_METHODS
from streamlit_nemotron_engine import LABELS as PREVIOUS_LABELS,WARM_METHODS as PREVIOUS_WARM
from streamlit_warm_engine import LOAD_QUERY,PRACTICE_QUERY

METHOD='minilm_haiku'
MINILM_BATCH_SIZE=8
LABELS=dict(PREVIOUS_LABELS)
LABELS['BM25 + MiniLM + Haiku (top 20)']=METHOD
WARM_METHODS=PREVIOUS_WARM | {METHOD}


class HaikuStreamlitSearch(NemotronStreamlitSearch):
    def __init__(self):
        super().__init__();self.minilm_engine=None;self.minilm_assets=None;self.minilm_ready=None
        self.haiku_client=HaikuLiveClient()

    def _ensure_minilm(self):
        assets=file_signature([ROOT/n for n in ['streamlit_haiku_engine.py','quality_experiment_search.py','quality_model_worker.py','quality_cross_encoder.py',
            'resource_pilots/cross_encoder_minilm/model_manifest.json','results/ndcg_improvement/selected_lexical.joblib',
            'results/ndcg_improvement/lexical_summary.json']])
        if self.minilm_engine is None or assets!=self.minilm_assets:
            if self.minilm_engine is not None:self.minilm_engine.close()
            self.minilm_engine=QualitySearch(minilm_batch_size=MINILM_BATCH_SIZE);self.minilm_assets=assets;self.minilm_ready=None

    def _ready_minilm_key(self):
        worker=self.minilm_engine.minilm;p=worker.state.get('process')
        if p is None or p.poll() is not None:return None
        return self.minilm_assets,p.pid,worker.state.get('revision')

    def prepare(self,name,use_inverted=True,use_postgres=True):
        if name!=METHOD:return super().prepare(name,use_inverted,use_postgres)
        with self.lock:
            #A metadata GET only; keep local preparation/fallback available if the service is down.
            try:self.haiku_client.prepare()
            except HaikuUnavailable:pass
            self._ensure_minilm();key=self._ready_minilm_key()
            if key is not None and self.minilm_ready is not None and self.minilm_ready[0]==key:
                return dict(self.minilm_ready[1],performed=False)
            tick=perf_counter();self.minilm_engine.search(LOAD_QUERY,'minilm',100);load=perf_counter()-tick
            tick=perf_counter();self.minilm_engine.search(PRACTICE_QUERY,'minilm',100);warm=perf_counter()-tick
            key=self._ready_minilm_key()
            if key is None:raise ValueError('MiniLM worker stopped during preparation')
            report=dict(method=name,status='ready',preparation_seconds=load+warm,extra_warmup_seconds=warm,
                load_and_first_pass_seconds=load,internal_requests=2,index_source='postgres')
            self.minilm_ready=(key,report);return dict(report,performed=True)

    def _haiku_search(self,query,top_k,compare):
        if not isinstance(query,str) or not query.strip():raise ValueError('Enter a scientific query')
        if not isinstance(top_k,int) or not 1<=top_k<=100:raise ValueError('Choose1–100 results')
        tick=perf_counter()
        with self.lock:
            self._ensure_minilm();base=self.minilm_engine.search(query.strip(),'minilm',100)
            baseline_seconds=perf_counter()-tick
            output=self.haiku_client.rerank(base['query'],base['results']);ids=output['ranking_ids'];trace=output['trace']
            original=base['ranking_ids'];lookup={p['document_id']:p for p in base['results']}
            if len(ids)!=100 or len(set(ids))!=100 or set(ids)!=set(original) or ids[20:]!=original[20:]:
                raise ValueError('Haiku changed candidate identity or ranks21–100')
            if trace['fallback'] and ids!=original:raise ValueError('Fallback must retain MiniLM ordering')
            papers=[]
            for i,d in enumerate(ids[:top_k],1):
                paper=dict(lookup[d],rank=i,minilm_rank=lookup[d]['rank'])
                if not trace['fallback']:paper.update(score=None,score_kind='rank_only')
                papers.append(paper)
            score_label='MiniLM relevance logit (fallback)' if trace['fallback'] else 'Haiku order (no numeric confidence)'
            result=dict(query=base['query'],model=METHOD,results=papers,score_label=score_label,comparison_requested=compare,
                paper_store='postgres',index_source='postgres',bm25_backend='multifield',experimental=True,candidate_count=100,
                haiku_trace=trace,baseline_request_seconds=baseline_seconds,request_latency_seconds=perf_counter()-tick)
            if compare:result['comparisons']={'minilm':dict(results=base['results'][:top_k],score_label='MiniLM relevance logit'),
                                             METHOD:dict(results=papers,score_label=score_label)}
            return result

    def normal_search(self,name,query,top_k=10,use_inverted=True,use_postgres=True):
        if name!=METHOD:return super().normal_search(name,query,top_k,use_inverted,use_postgres)
        return self._haiku_search(query,top_k,False)

    def search(self,name,query,top_k,compare_versions=False,use_inverted=True,use_postgres=True):
        if name!=METHOD:return super().search(name,query,top_k,compare_versions,use_inverted,use_postgres)
        if top_k not in (5,10,20) or not isinstance(compare_versions,bool):raise ValueError('Choose5,10 or20 results and a valid comparison option')
        return self._haiku_search(query,top_k,compare_versions)

    def close(self):
        self.haiku_client.close()
        if self.minilm_engine is not None:self.minilm_engine.close()
        super().close()
