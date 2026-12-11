"""Persistent local record worker; no psycopg installation in the app environment."""
import subprocess

from persistent_neural_client import NeuralWorker, ROOT, _stop, file_signature


class RecordWorker(NeuralWorker):
    def _start(self):
        process = self.state.get('process')
        revision = file_signature([ROOT/'postgres_record_client.py',ROOT/'postgres_record_worker.py',ROOT/'postgres_search.py'])
        if process is not None and process.poll() is None and self.state.get('revision') == revision:
            return process
        _stop(self.state)
        folder = ROOT.parent/'tmp/model-workers'; folder.mkdir(parents=True,exist_ok=True)
        log = (folder/f'postgres-{id(self)}.log').open('a')
        try:
            process = subprocess.Popen([str(ROOT/'.venv-postgres/bin/python'),'-u',str(ROOT/'postgres_record_worker.py')],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1,cwd=ROOT)
        except BaseException:
            log.close(); raise
        self.state.update(process=process,log=log,revision=revision)
        return process
