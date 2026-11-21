"""Collect every saved country, reusing cached downloads on subsequent runs."""

from datetime import datetime, timezone
import json
import time
from urllib.error import HTTPError
from urllib.parse import quote

from collect_articles import (
    CACHE_DIR, PROJECT_DIR, country_split, extract_article, fetch_article, save_article,
)
from create_database import main as create_database


def main():
    countries = (PROJECT_DIR / "countries.txt").read_text(encoding="utf-8").splitlines()
    if len(countries) != 50 or len(set(countries)) != 50:
        raise ValueError("Expected exactly 50 unique country names.")
    # Validate the assignments before downloading anything.
    splits = {country: country_split(country) for country in countries}
    create_database()
    results = []
    for index, country in enumerate(countries, start=1):
        for attempt in range(1, 4):
            try:
                cache_path = CACHE_DIR / f"{quote(country, safe='')}.json"
                if not cache_path.exists():
                    time.sleep(10)
                record = fetch_article(country)
                original, cleaned, passages = extract_article(
                    record["response"]["parse"]["text"]
                )
                article_id = save_article(
                    country, splits[country], record, original, cleaned, passages
                )
            except (OSError, ValueError) as error:
                print(f"[{index}/50] {country}, attempt {attempt}: {error}", flush=True)
                if attempt == 3:
                    results.append({"country": country, "status": "failed", "error": str(error)})
                else:
                    delay = 10 * attempt
                    if isinstance(error, HTTPError) and error.code in (429, 503):
                        retry_after = error.headers.get("Retry-After", "")
                        delay = max(60 * attempt, int(retry_after) if retry_after.isdigit() else 0)
                    print(f"Waiting {delay} seconds before retrying.", flush=True)
                    time.sleep(delay)
            else:
                results.append({
                    "country": country, "status": "saved", "split": splits[country],
                    "article_id": article_id, "passages": len(passages),
                    "cleaned_characters": len(cleaned),
                    "revision_id": record["response"]["parse"]["revid"],
                    "downloaded_at": record["downloaded_at"],
                })
                print(f"[{index}/50] Saved {country}: {len(passages)} passages", flush=True)
                break
        # Make requests sequentially and leave a pause between countries.
        time.sleep(1)

    report = {
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "results": results,
    }
    report_path = PROJECT_DIR / "data" / "collection_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    failures = [row for row in results if row["status"] == "failed"]
    print(f"Saved {len(results) - len(failures)}/50 articles. Report: {report_path}", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
