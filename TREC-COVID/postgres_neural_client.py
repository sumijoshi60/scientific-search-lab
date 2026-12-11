"""Isolated neural worker for database-built assets; legacy worker stays available."""
import subprocess
from persistent_neural_client import NeuralWorker,_stop,file_signature,ROOT


class DatabaseNeural(NeuralWorker):
    def revision(self):
        return file_signature([ROOT/n for n in ('postgres_neural_client.py','postgres_neural_worker.py',
            'postgres_index_assets.py','postgres_dataset.py','persistent_neural_worker.py')])

    def _start(self):
        process=self.state.get('process');revision=self.revision()
        if process is not None and process.poll() is None and self.state.get('revision')==revision:return process
        _stop(self.state);folder=ROOT.parent/'tmp/model-workers';folder.mkdir(parents=True,exist_ok=True)
        log=(folder/f'postgres-neural-{id(self)}.log').open('a')
        try:
            process=subprocess.Popen([str(ROOT/'.venv-semantic/bin/python'),'-u',str(ROOT/'postgres_neural_worker.py')],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1,cwd=ROOT)
        except BaseException:log.close();raise
        self.state.update(process=process,log=log,revision=revision);return process

    def semantic(self,dataset,query,version):return self.request('semantic',dataset=dataset,query=query,dataset_version=version)
