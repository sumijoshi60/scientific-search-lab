"""Stream database records into either existing model environment over local pipes."""
from contextlib import contextmanager
import subprocess

from persistent_neural_client import NeuralWorker,_stop,file_signature
from postgres_dataset import ROOT,DatasetDigest,identity


class CorpusClient(NeuralWorker):
    def _start(self):
        process=self.state.get('process')
        revision=file_signature([ROOT/n for n in ('postgres_corpus_client.py','postgres_corpus_worker.py',
            'postgres_dataset.py','postgres_record_worker.py','postgres_search.py')])
        if process is not None and process.poll() is None and self.state.get('revision')==revision:return process
        _stop(self.state)
        folder=ROOT.parent/'tmp/model-workers';folder.mkdir(parents=True,exist_ok=True)
        log=(folder/f'postgres-corpus-{id(self)}.log').open('a')
        try:
            process=subprocess.Popen([str(ROOT/'.venv-postgres/bin/python'),'-u',str(ROOT/'postgres_corpus_worker.py')],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1,cwd=ROOT)
        except BaseException:log.close();raise
        self.state.update(process=process,log=log,revision=revision)
        return process

    @contextmanager
    def snapshot(self):
        version=self.request('begin')
        try:yield version
        finally:self.request('finish')

    def batches(self,version,batch_size=256):
        digest=DatasetDigest();after=0
        while True:
            rows=self.request('scan',after=after,limit=batch_size)
            if not rows:break
            for row in rows:digest.add(row)
            after=rows[-1]['source_row']
            yield rows
        actual=digest.result()
        if any(actual[k]!=version[k] for k in actual):raise ValueError('Database stream differs from its verified snapshot')
