"""Try the separate BM25/Ettin fusion experiment without changing Streamlit."""
import argparse
import json

from ettin_rank_fusion import EttinFusionSearch,PERCENTAGES


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('query')
    parser.add_argument('--ettin-percent',type=int,choices=PERCENTAGES,default=75)
    parser.add_argument('--top-k',type=int,choices=range(1,101),default=10)
    args = parser.parse_args()
    engine = EttinFusionSearch()
    try:
        result = engine.search(args.query,args.ettin_percent,args.top_k)
        result.pop('ranking_ids')
        result.pop('ranking_scores')
        print(json.dumps(result,indent=2,ensure_ascii=False))
    finally:
        engine.close()
