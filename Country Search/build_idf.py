"""Build a sorted vocabulary and IDF values from development passage counts.

Run: python3 build_idf.py
Formula: IDF(token) = ln(number of passages / passages containing token).
"""

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math

from create_database import PROJECT_DIR


def calculate_idf(passage_counts):
    """Count each dictionary key once per passage, regardless of its TF."""
    passage_count = len(passage_counts)
    if passage_count == 0:
        raise ValueError("At least one passage is required to calculate IDF.")

    document_frequency = Counter()
    for counts in passage_counts:
        if any(type(count) is not int or count <= 0 for count in counts.values()):
            raise ValueError("Term frequencies must be positive integer counts.")
        # Updating with keys counts passage presence, rather than occurrences.
        document_frequency.update(counts.keys())

    vocabulary = sorted(document_frequency)
    terms = {
        token: {
            "document_frequency": document_frequency[token],
            "idf": math.log(passage_count / document_frequency[token]),
        }
        for token in vocabulary
    }
    return vocabulary, terms


def main():
    source_path = PROJECT_DIR / "data" / "term_frequencies.json"
    source_bytes = source_path.read_bytes()
    source = json.loads(source_bytes)
    passages = source["passages"]
    if source["split"] != "development":
        raise ValueError("IDF must be fitted only on development passages.")
    if len(passages) != source["passage_count"]:
        raise ValueError("Saved passage count does not match the passage records.")
    if len({p["passage_id"] for p in passages}) != len(passages):
        raise ValueError("Duplicate passage IDs would distort document frequency.")

    vocabulary, terms = calculate_idf([p["term_counts"] for p in passages])
    result = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "split": "development",
        "formula": "ln(N / document_frequency)",
        "passage_count": len(passages),
        "article_count": source["article_count"],
        "vocabulary_size": len(vocabulary),
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "terms": terms,
    }
    preview = {
        "passage_count": len(passages),
        "formula": result["formula"],
        "terms": {token: terms[token] for token in (
            "nepal", "capital", "kathmandu", "mountains", "country"
        ) if token in terms},
    }
    for filename, contents in (
        ("vocabulary.json", vocabulary),
        ("idf.json", result),
        ("idf_preview.json", preview),
    ):
        output = PROJECT_DIR / "data" / filename
        output.write_text(
            json.dumps(contents, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Saved: {output}")
    print(f"{len(vocabulary):,} unique tokens across {len(passages):,} development passages.")


if __name__ == "__main__":
    main()
