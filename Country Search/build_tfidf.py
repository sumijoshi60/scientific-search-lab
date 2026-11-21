"""Create normalized development passage vectors from saved TF and IDF.

Run: python3 build_tfidf.py
Only nonzero token weights are stored; omitted vocabulary positions are zero.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math

from create_database import PROJECT_DIR


def term_frequency(count, tf_mode="raw"):
    """Keep absent terms at zero; optionally damp repeated terms with a log."""
    if tf_mode not in {"raw", "log"}:
        raise ValueError("TF mode must be raw or log.")
    if type(count) is not int or count < 0:
        raise ValueError("A token count must be a nonnegative integer.")
    if count == 0:
        return 0.0
    return count if tf_mode == "raw" else 1 + math.log(count)


def vectorize(term_counts, idf_values, tf_mode="raw"):
    """Return raw weights, their magnitude, and normalized weights.

    Unknown terms are ignored so this function can later process queries using
    the fitted vocabulary. A zero vector remains empty, avoiding division by zero.
    """
    if tf_mode not in {"raw", "log"}:
        raise ValueError("TF mode must be raw or log.")
    raw_weights = {
        token: term_frequency(count, tf_mode) * idf_values[token]
        for token, count in term_counts.items()
        if token in idf_values and count > 0 and idf_values[token] > 0
    }
    magnitude = math.sqrt(math.fsum(weight ** 2 for weight in raw_weights.values()))
    normalized = {
        token: weight / magnitude for token, weight in raw_weights.items()
    } if magnitude else {}
    return raw_weights, magnitude, normalized


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tf", choices=("raw", "log"), default="raw")
    args = parser.parse_args()
    suffix = "_log" if args.tf == "log" else ""
    data_dir = PROJECT_DIR / "data"
    source_bytes = {
        name: (data_dir / name).read_bytes()
        for name in ("term_frequencies.json", "idf.json", "vocabulary.json")
    }
    frequencies = json.loads(source_bytes["term_frequencies.json"])
    fitted = json.loads(source_bytes["idf.json"])
    vocabulary = json.loads(source_bytes["vocabulary.json"])
    hashes = {name: hashlib.sha256(content).hexdigest() for name, content in source_bytes.items()}

    if fitted["source_sha256"] != hashes["term_frequencies.json"]:
        raise ValueError("Term frequencies changed. Rebuild IDF before creating vectors.")
    if frequencies["split"] != "development" or fitted["split"] != "development":
        raise ValueError("Build development vectors only at this stage.")
    if vocabulary != sorted(fitted["terms"]):
        raise ValueError("Vocabulary does not match IDF. Rebuild IDF and vocabulary.")
    passages = frequencies["passages"]
    if not passages or len(passages) != fitted["passage_count"]:
        raise ValueError("Passage count does not match the fitted IDF.")
    if len({p["passage_id"] for p in passages}) != len(passages):
        raise ValueError("Duplicate passage IDs found in term frequencies.")

    idf_values = {token: stats["idf"] for token, stats in fitted["terms"].items()}
    vectors = []
    preview = []
    for passage in passages:
        counts = passage["term_counts"]
        if not counts.keys() <= idf_values.keys():
            raise ValueError("A development token is missing from IDF.")
        raw, magnitude, normalized = vectorize(counts, idf_values, tf_mode=args.tf)
        record = {
            "passage_id": passage["passage_id"],
            "article_id": passage["article_id"],
            "country": passage["country"],
            "position": passage["position"],
            "magnitude_before_normalization": magnitude,
            "weights": normalized,
        }
        vectors.append(record)
        if passage["country"] in {"Nepal", "France", "Japan"} and passage["position"] == 0:
            preview.append({
                **record,
                "calculations": {
                    token: {
                        "raw_count": count,
                        "tf": term_frequency(count, args.tf),
                        "idf": idf_values[token],
                        "tfidf": raw.get(token, 0.0),
                        "normalized_tfidf": normalized.get(token, 0.0),
                    }
                    for token, count in counts.items()
                },
            })

    result = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "split": "development",
        "tf_mode": args.tf,
        "tfidf_formula": ("(1 + ln(raw_term_count)) * ln(N / document_frequency)"
                          if args.tf == "log" else "raw_term_count * ln(N / document_frequency)"),
        "normalization": "L2: divide each weight by the vector magnitude",
        "storage": "Token-keyed sparse vectors; omitted vocabulary positions are zero",
        "source_sha256": hashes,
        "article_count": frequencies["article_count"],
        "passage_count": len(vectors),
        "dimensions": len(vocabulary),
        "empty_vector_count": sum(not record["weights"] for record in vectors),
        "passages": vectors,
    }
    for filename, contents in (
        (f"tfidf_vectors{suffix}.json", result), (f"tfidf_preview{suffix}.json", preview),
    ):
        output = data_dir / filename
        output.write_text(
            json.dumps(contents, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Saved: {output}")
    print(f"{len(vectors):,} passage vectors; {len(vocabulary):,} vocabulary dimensions; "
          f"{result['empty_vector_count']} zero vectors.")


if __name__ == "__main__":
    main()
