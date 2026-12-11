"""One lazy, serialized neural worker per live Streamlit resource."""
import json
from pathlib import Path
import selectors
import subprocess
import threading
import weakref

ROOT=Path(__file__).resolve().parent

def file_signature(paths):
    return tuple((str(p),p.stat().st_dev,p.stat().st_ino,p.stat().st_size,
                  p.stat().st_mtime_ns,p.stat().st_ctime_ns) for p in paths)

def _stop(state):
    process=state.pop('process',None)
    if process is None:return
    try:
        if process.stdin:process.stdin.close()
        process.wait(timeout=3)
    except (OSError,subprocess.TimeoutExpired):
        if process.poll() is None:
            process.terminate()
            try:process.wait(timeout=3)
            except subprocess.TimeoutExpired:process.kill();process.wait()
    finally:
        if process.stdout:process.stdout.close()
        log=state.pop('log',None)
        if log:log.close()

class NeuralWorker:
    def __init__(self,timeout=180):
        self.timeout=timeout;self.lock=threading.RLock();self.state={};self.serial=0
        self.finalizer=weakref.finalize(self,_stop,self.state)

    def _start(self):
        process=self.state.get('process')
        revision=file_signature([Path(__file__),ROOT/'persistent_neural_worker.py'])
        if process is not None and process.poll() is None and self.state.get('revision')==revision:return process
        _stop(self.state)
        folder=ROOT.parent/'tmp/model-workers';folder.mkdir(parents=True,exist_ok=True)
        log=(folder/f'neural-{id(self)}.log').open('a')
        try:
            process=subprocess.Popen([str(ROOT/'.venv-semantic/bin/python'),'-u',str(ROOT/'persistent_neural_worker.py')],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1,cwd=ROOT)
        except BaseException:log.close();raise
        self.state.update(process=process,log=log,revision=revision)
        return process

    def request(self,operation,**payload):
        with self.lock:
            process=self._start();self.serial+=1
            try:
                process.stdin.write(json.dumps(dict(id=self.serial,operation=operation,**payload))+'\n');process.stdin.flush()
                with selectors.DefaultSelector() as selector:
                    selector.register(process.stdout,selectors.EVENT_READ)
                    if not selector.select(self.timeout):raise TimeoutError('Neural worker timed out')
                line=process.stdout.readline()
                if not line:raise OSError('Neural worker stopped; retry the search to reload it')
                response=json.loads(line)
                if response.get('id')!=self.serial:raise ValueError('Neural worker response does not match the request')
            except (OSError,ValueError,TimeoutError):_stop(self.state);raise
            if not response.get('ok'):raise ValueError(response.get('error','Neural worker failed'))
            return response['result']

    def semantic(self,dataset,query):return self.request('semantic',dataset=dataset,query=query)
    def rerank(self,query,candidates):return self.request('rerank',query=query,candidates=candidates)
    def stats(self):return self.request('stats')
    def close(self):
        with self.lock:_stop(self.state)
