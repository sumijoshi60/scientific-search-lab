"""Flag train/test query pairs for human review using word-set Jaccard."""

import argparse
import csv
import hashlib
import json
import platform
import re
from pathlib import Path

import pyarrow
import pyarrow.parquet as pq


def words(text):
    # Punctuation separates words. Keep numbers and negation; no stemming.
    return re.findall(r"[^\W_]+", text.lower(), flags=re.UNICODE)


def jaccard(left, right):
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def load_inputs(raw):
    records = pq.read_table(raw / "queries.parquet", columns=["_id", "text"]).to_pylist()
    queries = {str(row["_id"]): row["text"] for row in records}
    if len(queries) != len(records) or any(not key or not text for key, text in queries.items()):
        raise ValueError("Query IDs must be unique and nonempty; text must be nonempty.")
    splits = {}
    for split in ("train", "test"):
        with (raw / "qrels" / f"{split}.tsv").open() as stream:
            # Only membership is used: document IDs and relevance scores are ignored.
            splits[split] = {row["query-id"] for row in csv.DictReader(stream, delimiter="\t")}
        if splits[split] - queries.keys():
            raise ValueError(f"Missing query records for {split}")
    if splits["train"] & splits["test"]:
        raise ValueError("Query IDs overlap between splits.")
    if set(queries) != splits["train"] | splits["test"]:
        raise ValueError("Some queries have no split membership.")
    return queries, splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Review screening cutoff, not a related/unrelated decision")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("threshold must be between 0 and 1")
    root = Path(__file__).resolve().parent
    raw, output = root / "data" / "raw", root / "results" / "query_overlap"
    queries, splits = load_inputs(raw)
    sequences = {key: words(text) for key, text in queries.items()}
    tokens = {key: set(value) for key, value in sequences.items()}
    if any(not value for value in tokens.values()):
        raise ValueError("A query has no usable tokens.")
    pairs = []
    for train_id in sorted(splits["train"], key=int):
        for test_id in sorted(splits["test"], key=int):
            left, right = tokens[train_id], tokens[test_id]
            pairs.append({
                "train_id": train_id, "test_id": test_id,
                "jaccard": jaccard(left, right),
                "shared_words": len(left & right), "distinct_words": len(left | right),
                "normalized_exact": sequences[train_id] == sequences[test_id],
            })
    pairs.sort(key=lambda row: (-row["jaccard"], int(row["train_id"]), int(row["test_id"])))
    output.mkdir(parents=True, exist_ok=True)
    with (output / "all_pairs.tsv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pairs[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(pairs)
    candidates = [row for row in pairs if row["jaccard"] >= args.threshold]
    with (output / "review_candidates.tsv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pairs[0]) + [
            "train_text", "test_text", "shared_tokens", "train_only", "test_only", "review_decision"
        ], delimiter="\t")
        writer.writeheader()
        for row in candidates:
            left, right = tokens[row["train_id"]], tokens[row["test_id"]]
            writer.writerow(dict(row, train_text=queries[row["train_id"]],
                                 test_text=queries[row["test_id"]],
                                 shared_tokens=" | ".join(sorted(left & right)),
                                 train_only=" | ".join(sorted(left - right)),
                                 test_only=" | ".join(sorted(right - left)), review_decision="pending"))
    summary = {
        "queries": len(queries), "train_queries": len(splits["train"]),
        "test_queries": len(splits["test"]), "pairs_compared": len(pairs),
        "screening_threshold": args.threshold, "candidate_pairs": len(candidates),
        "distinct_train_candidates": len({row["train_id"] for row in candidates}),
        "distinct_test_candidates": len({row["test_id"] for row in candidates}),
        "normalized_exact_pairs": sum(row["normalized_exact"] for row in pairs),
        "pairs_at_or_above": {str(cutoff): sum(row["jaccard"] >= cutoff for row in pairs)
                               for cutoff in (0.5, 0.7, 0.9, 1.0)},
        "method": "Lowercase Unicode letter/number tokens; punctuation separates tokens; word sets; no stopword removal, stemming, or number/negation removal.",
        "status": "Candidates only; human review pending. No split changes or retrieval evaluation.",
        "python_version": platform.python_version(), "pyarrow_version": pyarrow.__version__,
        "input_sha256": {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in sorted([raw / "queries.parquet", raw / "qrels" / "train.tsv", raw / "qrels" / "test.tsv"])},
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
