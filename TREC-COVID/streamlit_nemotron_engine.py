"""One optional free API pass after the shared evaluated Ettin68/BM25 route."""
from time import perf_counter

from nemotron_free_client import NemotronFreeClient
from streamlit_ettin68_engine import Ettin68StreamlitSearch,ETTIN_METHODS
from streamlit_ettin68_engine import LABELS as PREVIOUS_LABELS,WARM_METHODS as PREVIOUS_WARM

LABELS=dict(PREVIOUS_LABELS)
LABELS['Ettin-68M + BM25 + Nemotron (free)']='nemotron'
WARM_METHODS=PREVIOUS_WARM | {'nemotron'}


class NemotronStreamlitSearch(Ettin68StreamlitSearch):
    def __init__(self):
        super().__init__()
        self.nemotron_client=NemotronFreeClient()

    def prepare(self,name,use_inverted=True,use_postgres=True):
        if name!='nemotron':return super().prepare(name,use_inverted,use_postgres)
        #Only warm the existing base; never spend an API call on preparation.
        return dict(super().prepare('ettin68_fusion75',use_inverted,use_postgres),method=name)

    def _nemotron_search(self,query,top_k,compare):
        if not isinstance(query,str) or not query.strip():raise ValueError('Enter a scientific query')
        if not isinstance(top_k,int) or not 1<=top_k<=100:raise ValueError('Choose1–100 results')
        tick=perf_counter()
        with self.lock:
            base=super().normal_search('ettin68_fusion75',query,100)
            baseline_seconds=perf_counter()-tick
            output=self.nemotron_client.rerank(base['query'],base['results'])
            ids=output['ranking_ids'];trace=output['trace']
            lookup={p['document_id']:p for p in base['results']}
            if len(ids)!=len(lookup) or len(set(ids))!=len(ids) or set(ids)!=set(lookup):
                raise ValueError('Nemotron candidate membership changed')
            if ids[20:]!=[p['document_id'] for p in base['results'][20:]]:
                raise ValueError('Nemotron changed ranks21–100')
            rows=[]
            for rank,d in enumerate(ids[:top_k],1):
                paper=dict(lookup[d],rank=rank)
                if not trace['fallback']:
                    paper.update(fusion_rank=lookup[d]['rank'],score=None,score_kind='rank_only')
                rows.append(paper)
            label='Weighted RRF score (original ranking)' if trace['fallback'] else 'Nemotron order (no numeric confidence)'
            result=dict(base,model='nemotron',results=rows,score_label=label,
                comparison_requested=compare,nemotron_trace=trace,
                baseline_request_seconds=baseline_seconds,request_latency_seconds=perf_counter()-tick)
            if compare:
                result['comparisons']={'ettin68_fusion75':dict(results=base['results'][:top_k],score_label=base['score_label']),
                                       'nemotron':dict(results=rows,score_label=label)}
            return result

    def normal_search(self,name,query,top_k=10,use_inverted=True,use_postgres=True):
        if name!='nemotron':return super().normal_search(name,query,top_k,use_inverted,use_postgres)
        return self._nemotron_search(query,top_k,False)

    def search(self,name,query,top_k,compare_versions=False,use_inverted=True,use_postgres=True):
        if name!='nemotron':return super().search(name,query,top_k,compare_versions,use_inverted,use_postgres)
        if top_k not in (5,10,20) or not isinstance(compare_versions,bool):raise ValueError('Choose5,10 or20 results and a valid comparison option')
        return self._nemotron_search(query,top_k,compare_versions)
