"""Additive 68M route reusing the current complete BM25/PostgreSQL search path."""
import subprocess

from ettin_quality_search import EttinQualitySearch, EttinWorker
from persistent_neural_client import _stop, file_signature
from quality_experiment_search import QualitySearch, ROOT


class Ettin68Worker(EttinWorker):
    def _start(self):
        process = self.state.get('process')
        revision = file_signature([ROOT/'ettin68_model_worker.py',ROOT/'ettin68_reranker.py',
                                   ROOT/'resource_pilots/ettin68/model_manifest.json'])
        if process is not None and process.poll() is None and self.state.get('revision') == revision:
            return process
        _stop(self.state)
        folder = ROOT.parent/'tmp/model-workers'
        folder.mkdir(parents=True,exist_ok=True)
        log = (folder/f'ettin68-{id(self)}.log').open('a')
        try:
            process = subprocess.Popen([str(ROOT/'.venv-ettin32/bin/python'),'-u',
                str(ROOT/'ettin68_model_worker.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                stderr=log,text=True,bufsize=1,cwd=ROOT)
        except BaseException:
            log.close()
            raise
        self.state.update(process=process,log=log,revision=revision)
        return process


class Ettin68QualitySearch(EttinQualitySearch):
    def __init__(self):
        self.base = QualitySearch()
        self.worker = Ettin68Worker()

    def search(self,query,top_k=10):
        result = super().search(query,top_k)
        result['method'] = 'new_bm25_ettin68'
        return result
