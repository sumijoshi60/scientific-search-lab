"""Test-only guard: block original data inputs in the parent and all Python workers."""
import builtins
import io
import os
from pathlib import Path

root=Path(os.environ['SEARCH_BENCH_SOURCE_ROOT'])/'TREC-COVID'
blocked=[root/'data/raw/corpus.jsonl',root/'data/index/bm25_inverted',
         root/'data/index/semantic_static_retrieval',root/'results/exploratory/bm25/model.joblib']

def guarded(function):
    def open_checked(path,*args,**kwargs):
        if isinstance(path,(str,bytes,os.PathLike)):
            candidate=Path(os.fsdecode(path)).absolute()
            if any(candidate==p or p in candidate.parents for p in blocked):
                raise PermissionError('Original file-backed input blocked by test guard: '+str(candidate))
        return function(path,*args,**kwargs)
    return open_checked

builtins.open=guarded(builtins.open)
io.open=guarded(io.open)
os.open=guarded(os.open)
os.stat=guarded(os.stat)
os.lstat=guarded(os.lstat)
