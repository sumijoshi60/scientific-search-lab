"""Persistent isolated model process. Requests contain query/papers, never labels."""
import contextlib
import json
import os
import sys


def main():
    model = None
    for line in sys.stdin:
        request = json.loads(line)
        try:
            with contextlib.redirect_stdout(sys.stderr):
                if request['operation']=='stats':
                    result = dict(pid=os.getpid(),loaded=model is not None,
                                  memory=model.memory if model else None)
                elif request['operation']=='rerank':
                    if model is None:
                        from ettin68_reranker import Ettin68Reranker
                        model = Ettin68Reranker()
                    rows,trace = model.rerank(request['query'],request['candidates'])
                    result = dict(results=rows,trace=trace)
                else:
                    raise ValueError('Unsupported Ettin operation')
            response = dict(id=request['id'],ok=True,result=result)
        except Exception as error:
            response = dict(id=request['id'],ok=False,error=type(error).__name__+': '+str(error))
        print(json.dumps(response),flush=True)


if __name__=='__main__':
    main()
