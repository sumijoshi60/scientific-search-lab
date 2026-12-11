"""Experimental complete query route; existing apps and engines stay unchanged."""
import subprocess
from time import perf_counter

from persistent_neural_client import NeuralWorker, _stop, file_signature
from quality_experiment_search import QualitySearch, ROOT


class EttinWorker(NeuralWorker):
    def _start(self):
        process = self.state.get('process')
        revision = file_signature([ROOT/'ettin_model_worker.py',ROOT/'ettin_reranker.py',
                                   ROOT/'resource_pilots/ettin32/model_manifest.json'])
        if process is not None and process.poll() is None and self.state.get('revision')==revision:
            return process
        _stop(self.state)
        folder = ROOT.parent/'tmp/model-workers'
        folder.mkdir(parents=True,exist_ok=True)
        log = (folder/f'ettin-{id(self)}.log').open('a')
        try:
            process = subprocess.Popen([str(ROOT/'.venv-ettin32/bin/python'),'-u',
                str(ROOT/'ettin_model_worker.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                stderr=log,text=True,bufsize=1,cwd=ROOT)
        except BaseException:
            log.close()
            raise
        self.state.update(process=process,log=log,revision=revision)
        return process


class EttinQualitySearch:
    def __init__(self):
        self.base = QualitySearch()
        self.worker = EttinWorker()

    def search(self,query,top_k=10):
        if not 1<=top_k<=100:
            raise ValueError('Choose 1–100 results')
        start = perf_counter()
        base = self.base.search(query,'lexical',100)
        retrieval_seconds = perf_counter()-start
        tick = perf_counter()
        result = self.worker.rerank(query,base['results'])
        ipc_seconds = perf_counter()-tick
        rows = result['results']
        return dict(query=query,method='new_bm25_ettin32',results=rows[:top_k],
            ranking_ids=[r['document_id'] for r in rows],ranking_scores=[r['score'] for r in rows],
            request_seconds=perf_counter()-start,retrieval_and_lookup_seconds=retrieval_seconds,
            neural_ipc_seconds=ipc_seconds,reranking_seconds=result['trace']['seconds'],
            candidates=base['candidates'])

    def close(self):
        self.worker.close()
        self.base.close()
