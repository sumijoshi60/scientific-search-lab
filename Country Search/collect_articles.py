"""Fetch a country article and save readable paragraphs in SQLite.

Run with: .venv/bin/python collect_articles.py Nepal
Cached downloads are reused unless --refresh is supplied.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from bs4 import BeautifulSoup

from create_database import DATABASE_PATH, PROJECT_DIR, main as create_database


API_URL = "https://en.wikipedia.org/w/api.php"
CACHE_DIR = PROJECT_DIR / "data" / "raw"
EXCLUDED_SECTIONS = {
    "see also", "citations", "notes", "footnotes", "references",
    "notes and references", "bibliography", "sources", "further reading",
    "external links",
}


def country_split(country):
    """Only accept countries already assigned to exactly one saved split."""
    matches = []
    for split in ("development", "test"):
        names = (PROJECT_DIR / f"{split}_countries.txt").read_text(
            encoding="utf-8"
        ).splitlines()
        if country in names:
            matches.append(split)
    if len(matches) != 1:
        raise ValueError(f"{country!r} must appear in exactly one country split.")
    return matches[0]


def fetch_article(country, refresh=False):
    """Cache the full API response, timestamp, and revision for reproducibility."""
    cache_path = CACHE_DIR / f"{quote(country, safe='')}.json"
    if cache_path.exists() and not refresh:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    parameters = {
        "action": "parse", "page": country, "prop": "text|revid",
        "redirects": 1, "format": "json", "formatversion": 2,
    }
    request = Request(
        API_URL + "?" + urlencode(parameters),
        headers={"User-Agent": (
            "CountrySearchLearningProject/0.1 "
            "(personal educational passage retrieval; Python urllib)"
        )},
    )
    with urlopen(request, timeout=60) as response:
        payload = json.load(response)
    if "error" in payload:
        raise ValueError(f"Wikipedia API error: {payload['error']}")
    if not payload.get("parse", {}).get("text"):
        raise ValueError("Wikipedia did not return article HTML.")

    record = {
        "country": country,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "api_url": request.full_url,
        "response": payload,
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    temporary.replace(cache_path)
    return record


def readable_text(element):
    # get_text() preserves spaces already present around inline links without
    # introducing spaces before punctuation or inside words.
    return re.sub(r"\s+", " ", element.get_text()).strip()


def extract_article(html):
    """Return original prose, cleaned prose, and one passage per paragraph.

    This first version indexes prose only: tables, captions, and lists are
    excluded. The cached HTML remains available for future extraction changes.
    """
    soup = BeautifulSoup(html, "html.parser")
    root = soup.select_one(".mw-parser-output")
    if root is None:
        raise ValueError("Could not find Wikipedia's main article content.")

    for element in root.select(
        "script, style, table, figure, figcaption, nav, aside, "
        ".hatnote, .shortdescription, .navbox, .sidebar, .infobox, "
        ".toc, .thumb, .mw-editsection, .metadata, .ambox, .reflist"
    ):
        element.decompose()

    blocks = root.find_all(["h2", "h3", "h4", "h5", "h6", "p"])
    original = "\n\n".join(filter(None, (readable_text(b) for b in blocks)))

    for element in root.select("sup.reference, .mw-ref, .noprint"):
        element.decompose()

    passages = []
    excluded_level = None
    for block in root.find_all(["h2", "h3", "h4", "h5", "h6", "p"]):
        if block.name.startswith("h"):
            level = int(block.name[1])
            if excluded_level is not None and level <= excluded_level:
                excluded_level = None
            title = readable_text(block).casefold()
            if excluded_level is None and title in EXCLUDED_SECTIONS:
                excluded_level = level
        elif excluded_level is None:
            text = readable_text(block)
            if text:
                passages.append(text)

    if not passages:
        raise ValueError("Extraction produced no article paragraphs.")
    return original, "\n\n".join(passages), passages


def save_article(country, split, record, original, cleaned, passages):
    parsed = record["response"]["parse"]
    url = "https://en.wikipedia.org/wiki/" + quote(
        parsed["title"].replace(" ", "_"), safe=""
    )
    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        # Preserve the article ID when refreshing its content.
        connection.execute("""
            INSERT INTO articles
                (country, url, downloaded_at, split, original_text, cleaned_text)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(country) DO UPDATE SET
                url = excluded.url,
                downloaded_at = excluded.downloaded_at,
                split = excluded.split,
                original_text = excluded.original_text,
                cleaned_text = excluded.cleaned_text
        """, (country, url, record["downloaded_at"], split, original, cleaned))
        article_id = connection.execute(
            "SELECT id FROM articles WHERE country = ?", (country,)
        ).fetchone()[0]
        # Replace the passages as one transaction so reruns cannot duplicate them.
        connection.execute("DELETE FROM passages WHERE article_id = ?", (article_id,))
        connection.executemany(
            "INSERT INTO passages (article_id, position, text) VALUES (?, ?, ?)",
            [(article_id, position, text) for position, text in enumerate(passages)],
        )
    return article_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("country", nargs="?", default="Nepal")
    parser.add_argument("--refresh", action="store_true", help="Download a fresh revision")
    args = parser.parse_args()

    try:
        split = country_split(args.country)
        record = fetch_article(args.country, refresh=args.refresh)
        original, cleaned, passages = extract_article(record["response"]["parse"]["text"])
        create_database()
        article_id = save_article(args.country, split, record, original, cleaned, passages)
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"Collection failed: {error}\n")

    print(f"Saved {args.country} ({split}), article ID {article_id}.")
    print(f"{len(passages)} passages; {len(cleaned):,} cleaned characters.")
    print(f"Wikipedia revision: {record['response']['parse']['revid']}")


if __name__ == "__main__":
    main()
