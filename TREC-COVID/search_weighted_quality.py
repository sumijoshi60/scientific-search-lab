"""Try a declared global weight without changing either Streamlit app."""
import argparse
import json

from weighted_quality_fusion import PERCENTAGES, WeightedQualitySearch


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('query')
    parser.add_argument('--minilm-percent', type=int, choices=PERCENTAGES, default=50)
    parser.add_argument('--top-k', type=int, choices=range(1,101), default=10)
    args = parser.parse_args()
    engine = WeightedQualitySearch()
    try:
        result = engine.search(args.query, args.minilm_percent, args.top_k)
        result.pop('ranking_ids')
        result.pop('ranking_scores')
        print(json.dumps(result, indent=2, ensure_ascii=False))
    finally:
        engine.close()
