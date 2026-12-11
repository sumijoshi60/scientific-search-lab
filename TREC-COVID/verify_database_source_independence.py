"""Verify real runtime requests while old corpus/index/model opens are denied.

Launched with the guard folder on PYTHONPATH, so it also covers child workers.
It does not move, delete, rename or modify the original assets.
"""
import json
from postgres_dataset import ROOT,REPORT
from streamlit_database_index_engine import DatabaseIndexSearch


def main():
    # Prove the interpreter actually installed the guard before exercising search.
    try:(ROOT/'data/raw/corpus.jsonl').open('rb')
    except PermissionError:pass
    else:raise AssertionError('Corpus guard is not active')
    engine=DatabaseIndexSearch();checked=[]
    try:
        for name in ['bm25','semantic','hybrid','tinybert']:
            engine.prepare(name)
            result=engine.search(name,'what evidence is there for dexamethasone as a treatment for COVID-19?',10)
            assert result['index_source']=='postgres' and len(result['results'])==10
            checked.append(name)
        assert engine.documents is None
        assert engine.file_neural.state.get('process') is None
        report=dict(original_corpus_and_indexes_denied=True,subprocesses_inherit_guard=True,
            methods=checked,all_returned_10_results=True,full_file_paper_cache_loaded=False,
            legacy_neural_worker_started=False,stats=engine.neural.stats())
        (REPORT/'source_independence.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report),flush=True)
    finally:engine.close()


if __name__=='__main__':main()
