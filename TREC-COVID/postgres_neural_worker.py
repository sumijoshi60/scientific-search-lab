"""Use database-built semantic assets with the unchanged encoder and reranker."""
import contextlib
import json
import sys

from persistent_neural_worker import Models
from postgres_index_assets import signature,load_dense


class DatabaseModels(Models):
    def __init__(self):super().__init__();self.expected_dataset=None

    def index(self,dataset):
        if dataset!='trec':raise ValueError('This worker serves only the TREC database-built index')
        key=(signature('semantic'),tuple(sorted(self.expected_dataset.items())))
        if dataset not in self.indexes or self.indexes[dataset][0]!=key:
            matrix,ids=load_dense(self.expected_dataset)
            self.indexes[dataset]=(key,matrix,ids)
            self.loads['indexes'][dataset]=self.loads['indexes'].get(dataset,0)+1
        return self.indexes[dataset][1:]

    def dispatch(self,message):
        if message.get('operation')=='semantic':
            self.expected_dataset=message['dataset_version']
        return super().dispatch(message)


def main():
    models=DatabaseModels()
    for line in sys.stdin:
        request=json.loads(line)
        try:
            with contextlib.redirect_stdout(sys.stderr):result=models.dispatch(request)
            response=dict(id=request['id'],ok=True,result=result)
        except Exception as error:response=dict(id=request['id'],ok=False,error=type(error).__name__+': '+str(error))
        print(json.dumps(response),flush=True)


if __name__=='__main__':main()
