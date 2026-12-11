"""Isolated context-scoring process; no relevance judgments or metric code."""
import argparse
import contextlib
import json
import os
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--configuration',choices=['whole1024','passages512'],required=True)
    args = parser.parse_args()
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
                        from ettin_context_reranker import EttinContextReranker
                        model = EttinContextReranker(args.configuration)
                    rows,trace = model.rerank(request['query'],request['candidates'])
                    result = dict(results=rows,trace=trace)
                else:raise ValueError('Unknown context operation')
            response = dict(id=request['id'],ok=True,result=result)
        except Exception as error:
            response = dict(id=request['id'],ok=False,error=type(error).__name__+': '+str(error))
        print(json.dumps(response),flush=True)


if __name__=='__main__':main()
