"""Persistent UI resources around the unchanged evaluated ranking functions."""
import json
from time import perf_counter

import joblib

from streamlit_engine import SingleModelSearch,ROOT,LABELS,ROCCHIO_MODELS,SEMANTIC_CONFIG
from semantic_core import sha
from semantic_streamlit import semantic_signature
from tinybert_streamlit import tinybert_signature
from persistent_neural_client import NeuralWorker,file_signature
from bm25_feedback_ui import load_feedback_transform,make_feedback
from bm25_rocchio import weighted_search
from rocchio import RocchioRanker
from rocchio_filtered import FilteredRocchioRanker

class PersistentSearch(SingleModelSearch):
    def __init__(self):
        super().__init__()
        self.models={};self.neural=NeuralWorker();self.model_loads={}
        self.documents=None;self.document_ids=None;self.papers=None
        self.feedback_assets=None;self.feedback_signature=None;self.core_signature=None

    def _verify_core(self):
        manifests=[ROOT/'results/bm25_rocchio/model_spec.json',ROOT.parent/'SciFact/results/optional_extensions_dev/protocol.json']
        expected={}
        for p in manifests:expected.update(json.loads(p.read_text())['source_sha256'])
        signature=file_signature([*manifests,*[ROOT.parent/n for n in expected]])
        if signature!=self.core_signature:
            for n,h in expected.items():
                if sha(ROOT.parent/n)!=h:raise ValueError('Evaluated ranking implementation changed: '+n)
            self.core_signature=signature

    def _share_documents(self,model):
        if self.documents is None:
            self.documents=model.documents;self.document_ids=model.ids
        else:
            if model.ids!=self.document_ids:raise ValueError('Cached corpus/ID alignment changed')
            model.documents=self.documents;model.ids=self.document_ids

    def _load(self,name):
        self._verify_core()
        if name not in set(LABELS.values()):raise ValueError('Unknown search version')
        if name in ROCCHIO_MODELS:
            record=ROOT/'results'/name/'model_spec.json';config=json.loads(record.read_text())
            base_record=ROOT/'results/rocchio/model_spec.json';base_spec=json.loads(base_record.read_text())
            path=ROOT/base_spec['base_model']
            extra=[base_record,*[ROOT.parent/n for n in config['source_sha256']],
                   *[ROOT.parent/n for n in base_spec['source_sha256']]]
            if name=='rocchio_filtered':extra.append(record.parent/config['stop_words_file'])
        elif name in ['baseline','improved']:
            record=ROOT/'data/index'/name/'build_config.json';config=json.loads(record.read_text())
            path=record.parent/'model.joblib';extra=[]
        else:
            record=ROOT/'results/exploratory'/name/'summary.json';config=json.loads(record.read_text())
            path=record.parent/'model.joblib';extra=[]
        corpus=ROOT/'data/raw/corpus.jsonl'
        signature=file_signature([record,path,corpus,*extra])
        cached=self.models.get(name)
        if cached is not None and cached[0]==signature:
            self.model=cached[1];self.loaded_name=name;self.fingerprint=signature;return
        if name in ROCCHIO_MODELS:
            for spec in [config,base_spec]:
                for n,h in spec['source_sha256'].items():
                    if sha(ROOT.parent/n)!=h:raise ValueError('Rocchio implementation changed')
            if sha(path)!=base_spec['base_model_sha256'] or sha(corpus)!=base_spec['corpus_sha256']:
                raise ValueError('Rocchio base or corpus changed')
            if name=='rocchio_filtered':
                stop_path=record.parent/config['stop_words_file']
                if sha(base_record)!=config['original_spec_sha256'] or sha(stop_path)!=config['stop_words_sha256']:
                    raise ValueError('Filtered Rocchio configuration changed')
            self._load('baseline');base=self.model
            model=(FilteredRocchioRanker(base,**config['parameters'],stop_words=json.loads(stop_path.read_text()))
                   if name=='rocchio_filtered' else RocchioRanker(base,**config['parameters']))
        else:
            expected=config['artifact_sha256']['model.joblib'] if name in ['baseline','improved'] else config['model_sha256']
            if sha(path)!=expected:raise ValueError('Saved model checksum mismatch')
            manifest=json.loads((ROOT/'results/download_manifest.json').read_text())
            corpus_hash=next(r['sha256'] for r in manifest['archive_members'] if r['local_path']=='data/raw/corpus.jsonl')
            if sha(corpus)!=corpus_hash:raise ValueError('Corpus differs from the evaluated dataset')
            model=joblib.load(path,mmap_mode='r')
            if len(model.ids)!=171332 or len(set(model.ids))!=171332 or model.ids!=[d['_id'] for d in model.documents]:
                raise ValueError('Saved model IDs and papers are misaligned')
            if hasattr(model,'validate'):model.validate()
            elif model.bm25.corpus_size!=171332:raise ValueError('BM25 corpus size differs')
            self._share_documents(model)
        self.models[name]=(signature,model);self.model=model;self.loaded_name=name;self.fingerprint=signature
        self.model_loads[name]=self.model_loads.get(name,0)+1

    def _records(self):
        if self.documents is None:
            corpus=ROOT/'data/raw/corpus.jsonl';manifest=json.loads((ROOT/'results/download_manifest.json').read_text())
            expected=next(r['sha256'] for r in manifest['archive_members'] if r['local_path']=='data/raw/corpus.jsonl')
            if sha(corpus)!=expected:raise ValueError('Corpus changed')
            self.documents=[json.loads(line) for line in corpus.open()]
            self.document_ids=[d['_id'] for d in self.documents]
        if self.papers is None:self.papers={d['_id']:d for d in self.documents}
        return self.papers

    def _feedback(self):
        paths=[ROOT/'results/bm25_rocchio/model_spec.json',ROOT/'results/bm25_rocchio/stop_words.json',
               ROOT/'results/interface_bm25_rocchio_assets/manifest.json',ROOT/'results/interface_bm25_rocchio_assets/vectorizer.joblib']
        key=file_signature(paths)
        if key!=self.feedback_signature:
            self.feedback_assets=load_feedback_transform();self.feedback_signature=key
        return self.feedback_assets

    def _search_bm25_feedback(self,query,top_k,candidate_depth=None):
        self._load('bm25');vectorizer,stop_words,spec=self._feedback()
        saved=json.loads((ROOT/'results/exploratory/bm25/summary.json').read_text())
        if saved['model_sha256']!=spec['models']['bm25']['sha256']:raise ValueError('BM25 differs from feedback specification')
        started=perf_counter();original=self.model.search(query,top_k=max(top_k,spec['parameters']['feedback_documents'],candidate_depth or 0))
        first=perf_counter()-started;feedback=original[:spec['parameters']['feedback_documents']]
        tick=perf_counter();documents=[self._records()[d['document_id']] for d in feedback]
        trace=make_feedback(vectorizer,documents,query,stop_words,spec['parameters']);feedback_time=perf_counter()-tick
        tick=perf_counter();expanded=weighted_search(self.model,query,trace,top_k=top_k);second=perf_counter()-tick
        result=dict(query=query,model='bm25_rocchio',results=expanded,original_results=original[:top_k],
            original_latency_seconds=first,latency_seconds=perf_counter()-started,feedback_latency_seconds=feedback_time,
            second_pass_latency_seconds=second,experimental=True,score_label='BM25 score',feedback_trace=trace,
            feedback_papers=[dict(document_id=d['document_id'],title=d['title'],first_pass_bm25_score=d['score']) for d in feedback])
        if candidate_depth is not None:result['bm25_candidates']=original
        return result

    def _get_semantic(self,query):
        key=(query,semantic_signature())
        if key!=self.semantic_cache_key:
            self.semantic_cache=self.neural.semantic('trec',query);self.semantic_cache_key=key
        return self.semantic_cache

    def _search_semantic(self,query,top_k,name):
        if name=='semantic':
            dense=self._get_semantic(query)
            return dict(query=query,model=name,results=self._assemble(dense['rankings'][:top_k],self._records()),
                        latency_seconds=dense['latency_ms']/1000,experimental=True,score_label='Cosine similarity')
        return super()._search_semantic(query,top_k,name)

    def _search_tinybert(self,query,top_k):
        bm25_path=ROOT/'results/exploratory/bm25/model.joblib'
        key=(query,semantic_signature(),tinybert_signature(),sha(ROOT/'results/exploratory/bm25/summary.json'),
             file_signature([bm25_path]),sha(ROOT/'results/bm25_rocchio/model_spec.json'),
             sha(ROOT/'results/interface_bm25_rocchio_assets/manifest.json'))
        cached=key==self.tinybert_cache_key
        if not cached:
            base=self._search_semantic(query,100,'hybrid')
            neural=self.neural.rerank(query,base['results']);rerank_time=neural['trace']['latency_ms']/1000
            total=base['latency_seconds']+rerank_time
            comparisons={n:base['comparisons'][n] for n in ['bm25','bm25_rocchio','hybrid']}
            comparisons['tinybert']=dict(results=neural['results'],latency_seconds=total,score_label='TinyBERT relevance logit')
            self.tinybert_cache=dict(query=query,model='tinybert',results=neural['results'],comparisons=comparisons,
                latency_seconds=total,rerank_latency_seconds=rerank_time,rerank_trace=neural['trace'],
                hybrid_candidate_count=len(base['results']),candidate_counts=base['candidate_counts'],experimental=True,
                score_label='TinyBERT relevance logit',feedback_trace=base['feedback_trace'],feedback_papers=base['feedback_papers'])
            self.tinybert_cache_key=key
        response=dict(self.tinybert_cache);response['results']=response['results'][:top_k]
        response['comparisons']={n:dict(d,results=d['results'][:top_k]) for n,d in response['comparisons'].items()}
        response['rank_movements']=[dict(document_id=d['document_id'],title=d['title'],hybrid_rank=d['hybrid_rank'],
            reranked_rank=d['rank'],change=d['hybrid_rank']-d['rank'],score=d['score'],
            paper_truncated=d['document_id'] in response['rerank_trace']['truncated_ids']) for d in self.tinybert_cache['results']]
        response['cached_measurements']=cached
        return response

    def search(self,name,query,top_k):
        started=perf_counter();response=super().search(name,query,top_k)
        response['request_latency_seconds']=perf_counter()-started
        return response

    def close(self):self.neural.close()
