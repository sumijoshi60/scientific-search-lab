"""Rank SciFact papers with the saved TF-IDF matrix and cosine similarity."""

import argparse
import hashlib
import heapq
import json
from pathlib import Path
from time import perf_counter

import joblib
import pyarrow.parquet as pq
from scipy import sparse


ROOT = Path(__file__).resolve().parent


def rank_positive_scores(matrix, query_vector, document_ids, top_k):
    """Sparse dot product of unit vectors; positive scores, then stable ID ties."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    if query_vector.nnz == 0:
        return []
    scores = (matrix @ query_vector.T).tocoo()
    matches = ((int(row), float(score)) for row, score in zip(scores.row, scores.data) if score > 0)
    return heapq.nsmallest(top_k, matches, key=lambda pair: (-pair[1], document_ids[pair[0]]))


class SearchEngine:
    def __init__(self, root=ROOT):
        root = Path(root)
        index = root / "data" / "index" / "tfidf_baseline"
        config_path = index / "build_config.json"
        self.config_sha256 = hashlib.sha256(config_path.read_bytes()).hexdigest()
        config = json.loads(config_path.read_text())
        for name, expected in config["artifact_sha256"].items():
            if hashlib.sha256((index / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Saved artifact changed: {name}. Rebuild the TF-IDF index.")
        corpus_path = root / config["source"]["path"]
        if hashlib.sha256(corpus_path.read_bytes()).hexdigest() != config["source"]["sha256"]:
            raise ValueError("Corpus changed. Rebuild the TF-IDF index.")
        # This is the locally produced model, after checking its recorded hash.
        self.vectorizer = joblib.load(index / "vectorizer.joblib")
        self.matrix = sparse.load_npz(index / "document_matrix.npz")
        self.document_ids = json.loads((index / "document_ids.json").read_text())
        self.documents = pq.read_table(corpus_path, columns=["_id", "title", "text"]).to_pylist()
        expected_shape = (len(self.document_ids), len(self.vectorizer.vocabulary_))
        if (not sparse.isspmatrix_csr(self.matrix) or self.matrix.shape != expected_shape
                or self.document_ids != [row["_id"] for row in self.documents]):
            raise ValueError("Matrix rows, document IDs or vocabulary columns do not match.")

    def search(self, query, top_k=5):
        if not isinstance(query, str):
            raise TypeError("query must be text")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        started = perf_counter()
        query_vector = self.vectorizer.transform([query])
        tokens = set(self.vectorizer.build_analyzer()(query))
        known = sorted(tokens & self.vectorizer.vocabulary_.keys())
        unknown = sorted(tokens - self.vectorizer.vocabulary_.keys())
        ranked = rank_positive_scores(self.matrix, query_vector, self.document_ids, top_k)
        results = []
        for rank, (row, score) in enumerate(ranked, 1):
            document = self.documents[row]
            results.append(dict(rank=rank, document_id=self.document_ids[row],
                                title=document["title"], text=document["text"], score=score))
        elapsed = perf_counter() - started
        return dict(query=query, requested_top_k=top_k, returned=len(results),
                    status="ok" if results else "no_matching_terms", known_terms=known,
                    ignored_unknown_terms=unknown, results=results,
                    latency_seconds=elapsed,
                    timing_includes="Query transform, token diagnostics, sparse dot product, sorting and result assembly; excludes engine loading and output serialization",
                    ranking_policy="Positive cosine scores descending; exact ties by document ID string ascending; no zero-score padding",
                    index_config_sha256=self.config_sha256,
                    judgments_used_for_ranking=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--query", help="Text to search")
    source.add_argument("--development-query", help="Use a query ID from the working development split")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", type=Path, help="Optionally save the complete result as JSON")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    query = args.query
    if args.development_query is not None:
        split = json.loads((ROOT / "results" / "draft_split" / "split_ids.json").read_text())
        if args.development_query not in split["development"]:
            parser.error("This ID is not in the working development split.")
        queries = pq.read_table(ROOT / "data" / "raw" / "queries.parquet", columns=["_id", "text"]).to_pylist()
        query = next(row["text"] for row in queries if row["_id"] == args.development_query)
    result = SearchEngine().search(query, args.top_k)
    if args.development_query is not None:
        result["development_query_id"] = args.development_query
    encoded = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded)
        print(f"Saved {result['returned']} ranked papers to {args.output}")
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
