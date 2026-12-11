"""Try a separate quality experiment without changing the live app."""
import argparse
import json
from quality_experiment_search import QualitySearch,METHODS

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('query');parser.add_argument('--method',choices=METHODS,default='lexical')
    parser.add_argument('--top-k',type=int,default=10);args=parser.parse_args();engine=QualitySearch()
    try:
        result=engine.search(args.query,args.method,args.top_k)
        result.pop('ranking_ids');result.pop('ranking_scores')
        print(json.dumps(result,indent=2,ensure_ascii=False))
    finally:engine.close()
