"""Separate complete-query route for context comparisons; no app changes."""
import subprocess
from time import perf_counter

from persistent_neural_client import NeuralWorker,_stop,file_signature
from quality_experiment_search import QualitySearch,ROOT


class ContextWorker(NeuralWorker):
    def __init__(self,configuration):
        super().__init__()
        self.configuration = configuration

    def _start(self):
        process = self.state.get('process')
        revision = (self.configuration,file_signature([ROOT/n for n in [
            'ettin_context_worker.py','ettin_context_reranker.py','ettin_reranker.py',
            'resource_pilots/ettin_context/passages.py','resource_pilots/ettin32/model_manifest.json']]))
        if process is not None and process.poll() is None and self.state.get('revision')==revision:
            return process
        _stop(self.state)
        folder = ROOT.parent/'tmp/model-workers'
        folder.mkdir(parents=True,exist_ok=True)
        log = (folder/f'context-{self.configuration}-{id(self)}.log').open('a')
        try:
            process = subprocess.Popen([str(ROOT/'.venv-ettin32/bin/python'),'-u',
                str(ROOT/'ettin_context_worker.py'),'--configuration',self.configuration],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1,cwd=ROOT)
        except BaseException:
            log.close()
            raise
        self.state.update(process=process,log=log,revision=revision)
        return process


class EttinContextSearch:
    def __init__(self,configuration):
        if configuration not in {'whole1024','passages512'}:raise ValueError('Unknown context version')
        self.configuration = configuration
        self.base = QualitySearch()
        self.worker = ContextWorker(configuration)

    def search(self,query,top_k=10):
        if not 1<=top_k<=100:raise ValueError('Choose1–100 results')
        tick = perf_counter()
        base = self.base.search(query,'lexical',100)
        retrieval = perf_counter()-tick
        neural_start = perf_counter()
        neural = self.worker.rerank(query,base['results'])
        ipc = perf_counter()-neural_start
        rows = neural['results']
        return dict(query=query,configuration=self.configuration,results=rows[:top_k],
            ranking_ids=[d['document_id'] for d in rows],ranking_scores=[d['score'] for d in rows],
            request_seconds=perf_counter()-tick,retrieval_and_lookup_seconds=retrieval,
            reranking_seconds=neural['trace']['seconds'],neural_ipc_seconds=ipc,
            trace=neural['trace'],candidates=base['candidates'])

    def close(self):
        self.worker.close()
        self.base.close()
