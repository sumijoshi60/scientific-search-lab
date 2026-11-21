"""Try a saved experimental model without replacing the baseline app."""

import argparse
import hashlib
import json

import joblib

from run_experiments import EXPERIMENTS, protected_check


def main():
    choices = sorted(p.parent.name for p in EXPERIMENTS.glob("*/summary.json"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", choices=choices, required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("top-k must be positive")
    protected_check()
    folder = EXPERIMENTS / args.name
    summary = json.loads((folder / "summary.json").read_text())
    model_path = folder / "model.joblib"
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != summary["output_sha256"]["model.joblib"]:
        raise ValueError("Experimental model hash changed")
    model = joblib.load(model_path)
    print(json.dumps(dict(configuration=args.name, score_kind=summary["score_kind"],
                          query=args.query, results=model.search(args.query, args.top_k)), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
