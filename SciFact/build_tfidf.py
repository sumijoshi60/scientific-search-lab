"""Build the agreed full-corpus TF-IDF baseline, without ranking queries."""

import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pyarrow
import pyarrow.parquet as pq
import scipy
import sklearn
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer


PARAMETERS = dict(analyzer="word", lowercase=True, strip_accents=None,
                  token_pattern=r"(?u)[^\W_]+", ngram_range=(1, 1),
                  stop_words=None, min_df=1, max_df=1.0, max_features=None,
                  binary=False, sublinear_tf=False, use_idf=True,
                  smooth_idf=True, norm="l2")


def make_vectorizer():
    return TfidfVectorizer(**PARAMETERS, dtype=np.float64)


def document_text(document):
    return document["title"] + "\n" + document["text"]


def main():
    root = Path(__file__).resolve().parent
    source = root / "data" / "raw" / "corpus.parquet"
    documents = pq.read_table(source, columns=["_id", "title", "text"]).to_pylist()
    document_ids = [row["_id"] for row in documents]
    if len(documents) != 5183 or len(set(document_ids)) != len(document_ids):
        raise ValueError("Expected the full corpus with 5183 unique document IDs.")
    if any(not isinstance(row[key], str) or not row[key].strip()
           for row in documents for key in ("_id", "title", "text")):
        raise ValueError("Documents must have nonempty string IDs, titles and abstracts.")
    vectorizer = make_vectorizer()
    started = perf_counter()
    matrix = vectorizer.fit_transform(document_text(row) for row in documents).tocsr()
    build_seconds = perf_counter() - started
    matrix.sort_indices()
    squared_norms = np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel()
    if (not sparse.isspmatrix_csr(matrix) or not np.all(np.isfinite(matrix.data))
            or np.any(matrix.data <= 0) or not np.allclose(squared_norms, 1.0)):
        raise ValueError("TF-IDF must be a finite positive CSR matrix with unit-length rows.")
    terms = vectorizer.get_feature_names_out()
    output = root / "data" / "index" / "tfidf_baseline"
    output.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(output / "document_matrix.npz", matrix, compressed=True)
    joblib.dump(vectorizer, output / "vectorizer.joblib")
    np.save(output / "idf.npy", vectorizer.idf_, allow_pickle=False)
    (output / "document_ids.json").write_text(json.dumps(document_ids, indent=2) + "\n")
    vocabulary = {str(term): int(column) for term, column in vectorizer.vocabulary_.items()}
    (output / "vocabulary.json").write_text(json.dumps(vocabulary, sort_keys=True, indent=2) + "\n")

    # Reopen the actual saved files and verify both row and column alignment.
    restored_matrix = sparse.load_npz(output / "document_matrix.npz")
    restored_vectorizer = joblib.load(output / "vectorizer.joblib")
    restored_ids = json.loads((output / "document_ids.json").read_text())
    restored_idf = np.load(output / "idf.npy", allow_pickle=False)
    if ((restored_matrix != matrix).nnz or restored_ids != document_ids
            or restored_vectorizer.vocabulary_ != vocabulary
            or not np.array_equal(restored_idf, vectorizer.idf_)):
        raise ValueError("Saved artifacts did not round-trip correctly.")
    transformed = restored_vectorizer.transform(document_text(row) for row in documents).tocsr()
    difference = (transformed - restored_matrix).tocsr()
    if difference.nnz and np.max(np.abs(difference.data)) > 1e-12:
        raise ValueError("Restored transform does not reproduce the saved corpus vectors.")

    preview = []
    for index in range(3):
        row = matrix.getrow(index)
        strongest = sorted(zip(row.indices, row.data), key=lambda item: (-item[1], item[0]))[:8]
        preview.append(dict(matrix_row=index, document_id=document_ids[index],
                            title=documents[index]["title"], nonzero_terms=row.nnz,
                            top_weights=[dict(term=str(terms[column]), weight=float(weight))
                                         for column, weight in strongest]))
    (output / "preview.json").write_text(json.dumps(preview, indent=2) + "\n")
    artifact_names = ["document_matrix.npz", "document_ids.json", "vocabulary.json", "idf.npy", "vectorizer.joblib", "preview.json"]
    summary = dict(
        name="SciFact full-corpus TF-IDF baseline", document_fields="title + newline + abstract; no title boosting",
        row_order="Original corpus Parquet order; document_ids.json maps each matrix row to SciFact ID",
        parameters=dict(PARAMETERS, dtype="float64"), stemming=False,
        tf_formula="raw occurrence count", idf_formula="ln((1 + N) / (1 + document_frequency)) + 1",
        normalization="L2: divide each TF-IDF row by its Euclidean length",
        matrix=dict(format="CSR", rows=matrix.shape[0], columns=matrix.shape[1],
                    nonzero_values=matrix.nnz, zero_rows=int(np.count_nonzero(squared_norms == 0)),
                    density=float(matrix.nnz / (matrix.shape[0] * matrix.shape[1])),
                    csr_array_bytes=int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes),
                    equivalent_dense_bytes=int(matrix.shape[0] * matrix.shape[1] * matrix.dtype.itemsize)),
        fit_seconds=build_seconds,
        versions=dict(python=platform.python_version(), scikit_learn=sklearn.__version__, scipy=scipy.__version__,
                      numpy=np.__version__, pyarrow=pyarrow.__version__, joblib=joblib.__version__),
        source=dict(path="data/raw/corpus.parquet", sha256=hashlib.sha256(source.read_bytes()).hexdigest()),
        artifact_sha256={name: hashlib.sha256((output / name).read_bytes()).hexdigest() for name in artifact_names},
        checks="All corpus rows nonzero and L2-normalized; saved matrix/IDs/vocabulary/IDF round-trip; restored transform reproduces all document vectors",
        queries_used_to_fit=False, judgments_used_to_fit=False, retrieval_or_evaluation_run=False,
    )
    (output / "build_config.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
