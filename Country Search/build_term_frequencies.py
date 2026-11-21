"""Count tokens in development passages using raw counts as term frequency.

Run: python3 build_term_frequencies.py
Results are saved in data/term_frequencies.json and data/tf_preview.json.
"""

from collections import Counter
from datetime import datetime, timezone
import json
import sqlite3

from create_database import DATABASE_PATH, PROJECT_DIR
from preprocess import tokenize


def term_frequencies(text):
    """Return one raw occurrence count per token, in alphabetical order."""
    return dict(sorted(Counter(tokenize(text)).items()))


def build_term_frequencies():
    records = []
    preview = []
    # Only development data contributes to these counts.
    with sqlite3.connect(DATABASE_PATH.as_uri() + "?mode=ro", uri=True) as connection:
        rows = connection.execute("""
            SELECT p.id, a.id, a.country, p.position, p.text
            FROM passages AS p
            JOIN articles AS a ON a.id = p.article_id
            WHERE a.split = 'development'
            ORDER BY a.country, p.position
        """)
        for passage_id, article_id, country, position, text in rows:
            counts = term_frequencies(text)
            record = {
                "passage_id": passage_id,
                "article_id": article_id,
                "country": country,
                "position": position,
                "token_count": sum(counts.values()),
                "unique_token_count": len(counts),
                "term_counts": counts,
            }
            records.append(record)
            if country in {"Nepal", "France", "Japan"} and position == 0:
                preview.append({**record, "text": text})

    if not records:
        raise ValueError("No development passages found. Collect articles first.")

    result = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "split": "development",
        "tf_definition": "Raw count of a token within a preprocessed passage",
        "article_count": len({record["article_id"] for record in records}),
        "passage_count": len(records),
        "total_tokens": sum(record["token_count"] for record in records),
        "passages": records,
    }
    return result, preview


def main():
    result, preview = build_term_frequencies()
    output_dir = PROJECT_DIR / "data"
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, contents in (
        ("term_frequencies.json", result),
        ("tf_preview.json", preview),
    ):
        path = output_dir / filename
        path.write_text(
            json.dumps(contents, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Saved: {path}")

    print(f"{result['article_count']} development articles; "
          f"{result['passage_count']:,} passages; "
          f"{result['total_tokens']:,} token occurrences.")


if __name__ == "__main__":
    main()
