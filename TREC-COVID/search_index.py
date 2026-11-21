"""Search a verified saved TREC-COVID index; does not use relevance judgments."""
import argparse
import json
from time import perf_counter

import joblib

from evaluation_support import ROOT, sha
import exploratory_models  # Serializable exploratory model classes.


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name",choices=["baseline","improved","log_only","bm25","stem_stopwords"],default="baseline")
    parser.add_argument("--query",required=True)
    parser.add_argument("--top-k",type=int,default=5)
    args=parser.parse_args()
    if args.top_k<1:parser.error("top-k must be positive")
    if args.name in ("baseline","improved"):
        folder=ROOT/"data/index"/args.name
        info=json.loads((folder/"build_config.json").read_text())
        expected=info["artifact_sha256"]["model.joblib"]
    else:
        folder=ROOT/"results/exploratory"/args.name
        info=json.loads((folder/"summary.json").read_text())
        expected=info["model_sha256"]
    path=folder/"model.joblib"
    if sha(path)!=expected:raise ValueError("Saved model checksum mismatch")
    model=joblib.load(path)
    started=perf_counter()
    rows=model.search(args.query.strip(),args.top_k)
    elapsed=(perf_counter()-started)*1000
    print(json.dumps(dict(model=args.name,query=args.query.strip(),search_ms=elapsed,
                         experimental=args.name not in ("baseline","improved"),results=rows),indent=2,ensure_ascii=False))


if __name__=="__main__":main()
