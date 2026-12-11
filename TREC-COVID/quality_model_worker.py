"""Persistent experiment-only neural scoring; no judgments or training data."""
import argparse
import contextlib
import json
import os
import sys


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--kind',choices=['minilm','tinybert'],required=True)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--batch-size',type=int,choices=[8,16,32],default=16)
    args=parser.parse_args();model=None
    for line in sys.stdin:
        request=json.loads(line)
        try:
            with contextlib.redirect_stdout(sys.stderr):
                if request['operation']=='stats':result=dict(pid=os.getpid(),loaded=model is not None,kind=args.kind,device=args.device,
                    batch_size=model.batch_size if model is not None and args.kind=='minilm' else None)
                elif request['operation']=='rerank':
                    if model is None:
                        if args.kind=='minilm':
                            from quality_cross_encoder import MiniLM
                            model=MiniLM(args.device,batch_size=args.batch_size)
                        else:
                            from tinybert_reranker import TinyBERTReranker
                            model=TinyBERTReranker()
                    rows,trace=model.rerank(request['query'],request['candidates'])
                    result=dict(results=rows,trace=trace)
                else:raise ValueError('Unknown experiment worker operation')
            response=dict(id=request['id'],ok=True,result=result)
        except Exception as error:response=dict(id=request['id'],ok=False,error=type(error).__name__+': '+str(error))
        print(json.dumps(response),flush=True)


if __name__=='__main__':main()
