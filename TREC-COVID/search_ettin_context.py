"""Try a saved context configuration independently of the Streamlit app."""
import argparse
import json
from ettin_context_search import EttinContextSearch


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('query')
    parser.add_argument('--configuration',choices=['whole1024','passages512'],required=True)
    parser.add_argument('--top-k',type=int,choices=range(1,101),default=10)
    args = parser.parse_args()
    engine = EttinContextSearch(args.configuration)
    try:
        result = engine.search(args.query,args.top_k)
        result.pop('ranking_ids')
        result.pop('ranking_scores')
        print(json.dumps(result,indent=2,ensure_ascii=False))
    finally:engine.close()
