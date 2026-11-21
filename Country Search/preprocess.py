"""Prepare passage and query text for TF-IDF, and preview development data.

Examples:
    python3 preprocess.py
    python3 preprocess.py --text "What is the capital of Nepal?"
    python3 preprocess.py --country Nepal --limit 2
"""

import argparse
import json
from pathlib import Path
import re
import sqlite3
import unicodedata

from create_database import DATABASE_PATH, PROJECT_DIR


# A deliberately small baseline, shared by passages and queries. Negation
# words such as "not" and "no" remain, as do country names and numbers.
STOP_WORDS = frozenset("""
    a an the and or but if as at by for from in into of on to with
    is are was were be been being am do does did
    have has had having can could will would shall should may might must
    it its this that these those there here
    i me my we us our you your he him his she her they them their
    what which who whom whose where when why how
""".split())


def tokenize(text):
    """Return lowercase word/number tokens without changing the source text.

    Punctuation and hyphens separate tokens. Internal apostrophes are retained,
    except possessive 's, so "Nepal's" and "Nepal" match. Accents and repeated
    tokens are preserved. This baseline does not stem words or group numbers
    containing punctuation (e.g. 14,000 becomes 14 and 000).
    """
    normalized = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    normalized = re.sub(r"'s\b", "", normalized)
    words = re.findall(r"[^\W_]+(?:'[^\W_]+)*", normalized)
    return [word for word in words if word not in STOP_WORDS]


def preview_passages(countries, limit):
    """Read only development passages; test articles are excluded here."""
    uri = DATABASE_PATH.as_uri() + "?mode=ro"
    results = []
    with sqlite3.connect(uri, uri=True) as connection:
        for country in countries:
            rows = connection.execute("""
                SELECT p.id, p.position, p.text, a.url
                FROM passages AS p
                JOIN articles AS a ON p.article_id = a.id
                WHERE a.country = ? AND a.split = 'development'
                ORDER BY p.position
                LIMIT ?
            """, (country, limit)).fetchall()
            if not rows:
                raise ValueError(f"No development passages found for {country!r}.")
            for passage_id, position, text, url in rows:
                results.append({
                    "country": country, "passage_id": passage_id,
                    "position": position, "url": url, "text": text,
                    "tokens": tokenize(text),
                })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--text", help="Preview any text, such as a query")
    source.add_argument("--country", action="append", help="Development country; repeat as needed")
    parser.add_argument("--limit", type=int, default=1, help="Passages per country (default: 1)")
    parser.add_argument("--output", type=Path, help="Optionally save the preview as JSON")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be at least 1")

    try:
        if args.text is not None:
            result = [{"text": args.text, "tokens": tokenize(args.text)}]
        else:
            result = preview_passages(args.country or ["Nepal", "France", "Japan"], args.limit)
        rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        if args.output:
            output = args.output if args.output.is_absolute() else PROJECT_DIR / args.output
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(rendered, encoding="utf-8")
            print(f"Saved {len(result)} preview record(s) to {output}")
        else:
            print(rendered, end="")
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"Preprocessing failed: {error}\n")


if __name__ == "__main__":
    main()
