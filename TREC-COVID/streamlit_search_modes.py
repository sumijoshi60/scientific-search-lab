"""Selected-method searches and the preserved multi-version comparison path."""
from time import perf_counter

from streamlit_cached_engine import PersistentSearch
from streamlit_engine import LABELS as LEGACY_LABELS,EXPLORATORY,ROCCHIO_MODELS,SEMANTIC_CONFIG
from semantic_core import ROOT,rrf,sha
from semantic_streamlit import semantic_signature
from tinybert_streamlit import tinybert_signature
from persistent_neural_client import file_signature

# Comparison is now an explicit form option, rather than part of a method name.
LABELS={label.split(' — compare')[0]:method for label,method in LEGACY_LABELS.items()}

class SearchModes(PersistentSearch):
    def __init__(self):
        super().__init__()
        self.normal_tinybert_key=None
        self.normal_tinybert_result=None

    def _normal_hybrid(self,query,top_k):
        dense=self._get_semantic(query)
        self._load('bm25')
        tick=perf_counter();lexical=self.model.search(query,SEMANTIC_CONFIG['candidate_depth'])
        lexical_time=perf_counter()-tick
        tick=perf_counter()
        fused=rrf([[d['document_id'] for d in lexical],[d for d,_ in dense['rankings']]],
                  k=SEMANTIC_CONFIG['rrf_k'],top_k=top_k)
        fusion_time=perf_counter()-tick
        lexical_rank={d['document_id']:i for i,d in enumerate(lexical,1)}
        semantic_rank={d:i for i,(d,_) in enumerate(dense['rankings'],1)}
        return dict(query=query,model='hybrid',results=self._assemble(fused,self._records()),
            latency_seconds=dense['latency_ms']/1000+lexical_time+fusion_time,
            experimental=True,score_label='RRF score',
            candidate_counts=dict(bm25=len(lexical),semantic=len(dense['rankings'])),
            fusion_trace=[dict(document_id=d,bm25_rank=lexical_rank.get(d),semantic_rank=semantic_rank.get(d),rrf_score=s) for d,s in fused])

    def _normal_tinybert(self,query,top_k):
        key=(query,semantic_signature(),tinybert_signature(),
             sha(ROOT/'results/exploratory/bm25/summary.json'),
             file_signature([ROOT/'results/exploratory/bm25/model.joblib']))
        cached=key==self.normal_tinybert_key
        if not cached:
            base=self._normal_hybrid(query,100)
            neural=self.neural.rerank(query,base['results'])
            rerank_time=neural['trace']['latency_ms']/1000
            self.normal_tinybert_result=dict(query=query,model='tinybert',results=neural['results'],
                latency_seconds=base['latency_seconds']+rerank_time,rerank_latency_seconds=rerank_time,
                rerank_trace=neural['trace'],hybrid_candidate_count=len(base['results']),
                candidate_counts=base['candidate_counts'],experimental=True,score_label='TinyBERT relevance logit')
            self.normal_tinybert_key=key
        result=dict(self.normal_tinybert_result)
        result['results']=result['results'][:top_k]
        result['rank_movements']=[dict(document_id=d['document_id'],title=d['title'],hybrid_rank=d['hybrid_rank'],
            reranked_rank=d['rank'],change=d['hybrid_rank']-d['rank'],score=d['score'],
            paper_truncated=d['document_id'] in result['rerank_trace']['truncated_ids'])
            for d in self.normal_tinybert_result['results']]
        result['cached_measurements']=cached
        return result

    def normal_search(self,name,query,top_k=10):
        if name not in set(LABELS.values()):raise ValueError('Unknown search version')
        if not isinstance(query,str) or not query.strip():raise ValueError('Enter a scientific query')
        if not isinstance(top_k,int) or not 1<=top_k<=100:raise ValueError('Choose between 1 and 100 results')
        started=perf_counter();query=query.strip()
        with self.lock:
            if name=='tinybert':result=self._normal_tinybert(query,top_k)
            elif name=='hybrid':result=self._normal_hybrid(query,top_k)
            elif name=='semantic':result=self._search_semantic(query,top_k,'semantic')
            elif name=='bm25_rocchio':result=self._search_bm25_feedback(query,top_k)
            else:
                self._load(name);tick=perf_counter()
                if name in ROCCHIO_MODELS:rows,trace=self.model.search_with_trace(query,top_k=top_k)
                else:rows=self.model.search(query,top_k=top_k)
                result=dict(query=query,model=name,results=rows,latency_seconds=perf_counter()-tick,
                    experimental=name in EXPLORATORY,score_label='BM25 score' if name=='bm25' else 'Cosine similarity')
                if name in ROCCHIO_MODELS:
                    result['rocchio_trace']=trace
                    result['feedback_papers']=[dict(document_id=d['document_id'],
                        title=self._records()[d['document_id']]['title'],first_pass_cosine=d['first_pass_cosine'])
                        for d in trace['feedback_documents']]
            result['comparison_requested']=False
            result['request_latency_seconds']=perf_counter()-started
            return result

    def search(self,name,query,top_k,compare_versions=False):
        if top_k not in (5,10,20):raise ValueError('Choose 5, 10 or 20 results')
        if not isinstance(compare_versions,bool):raise ValueError('Comparison option must be true or false')
        if not compare_versions:return self.normal_search(name,query,top_k)
        result=super().search(name,query,top_k)
        result['comparison_requested']=True
        return result
