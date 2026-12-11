"""Try the separately evaluated PostgreSQL versions without changing Streamlit."""
import argparse
import json
from postgres_search import PostgresSearch

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('query');p.add_argument('--mode',choices=['or','and'],default='or')
    p.add_argument('--top-k',type=int,default=10);args=p.parse_args()
    engine=PostgresSearch(args.mode)
    try:print(json.dumps(dict(query=args.query,matching=args.mode,results=engine.search(args.query,args.top_k)),indent=2,ensure_ascii=False))
    finally:engine.close()
