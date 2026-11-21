"""Search development passages using saved TF-IDF and cosine similarity.

Example: python3 search.py "What is the capital of Nepal?" --top-k 3
"""

import argparse
from collections import Counter
import hashlib
import json
import math
import re
import sqlite3
import unicodedata

from build_tfidf import vectorize
from create_database import DATABASE_PATH, PROJECT_DIR
from preprocess import tokenize
from normalization import search_tokens, english_stemmer, STEMMER_VERSION


def cosine_similarity(query_weights, passage_weights):
    """Dot product of two already normalized sparse vectors."""
    return math.fsum(
        weight * passage_weights.get(token, 0.0)
        for token, weight in query_weights.items()
    )


def query_term_coverage(query_terms, passage_terms):
    """Fraction of distinct known query terms present in the passage."""
    unique = set(query_terms)
    return len(unique.intersection(passage_terms)) / len(unique) if unique else 0.0


def find_country_mentions(query, country_names):
    """Find whole-name word sequences with spans in the original query.

    Normalize word values without losing original offsets. Offsets are Python
    character positions, end-exclusive; possessive endings belong to the mention.
    No stop words, demonyms, answer labels, or aliases are used.
    """
    word_matches = list(re.finditer(r"[^\W_]+", query))
    query_words = [unicodedata.normalize("NFKC", match.group()).casefold()
                   for match in word_matches]
    mentions = []
    for country in country_names:
        name = re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", country).casefold())
        if not name:
            continue
        for start in range(len(query_words) - len(name) + 1):
            if query_words[start:start + len(name)] != name:
                continue
            begin = word_matches[start].start()
            end = word_matches[start + len(name) - 1].end()
            possessive = re.match(r"['’](?:s\b)?", query[end:], flags=re.IGNORECASE)
            if possessive:
                end += possessive.end()
            mentions.append({"country": country, "start": begin, "end": end,
                             "text": query[begin:end]})
    return sorted(mentions, key=lambda match: (match["start"], match["end"], match["country"]))


def detect_countries(query, country_names):
    """Return distinct canonical country names found in the query."""
    return sorted({match["country"] for match in find_country_mentions(query, country_names)})


def omit_mentions(query, mentions):
    """Remove matched spans only, preserving identical words elsewhere."""
    characters = list(query)
    for mention in mentions:
        characters[mention["start"]:mention["end"]] = [" "] * (mention["end"] - mention["start"])
    return re.sub(r"\s+", " ", "".join(characters)).strip()


class SearchEngine:
    def __init__(self, tf_mode="raw", ranking_mode="cosine", country_aware=False,
                 omit_country_terms=False, normalization="none"):
        if tf_mode not in {"raw", "log"}:
            raise ValueError("TF mode must be raw or log.")
        if ranking_mode not in {"cosine", "coverage"}:
            raise ValueError("Ranking mode must be cosine or coverage.")
        if omit_country_terms and not country_aware:
            raise ValueError("Country-mention omission requires country-aware retrieval.")
        if normalization not in {"none", "snowball"}:
            raise ValueError("Normalization must be none or snowball.")
        if normalization == "snowball":
            english_stemmer()
            if tf_mode != "log":
                raise ValueError("The stemmed experiment requires --tf log.")
        self.normalization = normalization
        self.tf_mode = tf_mode
        self.ranking_mode = ranking_mode
        self.country_aware = country_aware
        self.omit_country_terms = omit_country_terms
        if country_aware:
            self.country_names = (PROJECT_DIR / "countries.txt").read_text(encoding="utf-8").splitlines()
        data_dir = PROJECT_DIR / "data"
        if normalization == "snowball":
            data_dir = data_dir / "stemmed"
        suffix = "_log" if tf_mode == "log" else ""
        self.index_path = data_dir / f"tfidf_vectors{suffix}.json"
        index = json.loads(self.index_path.read_text(encoding="utf-8"))
        if normalization == "snowball" and (index.get("token_normalization") != "snowball" or index.get("stemmer_version") != STEMMER_VERSION):
            raise ValueError("Stemmed index configuration mismatch. Rebuild the stemmed index.")
        if index.get("tf_mode", "raw") != tf_mode:
            raise ValueError("Selected TF mode does not match the saved index.")
        if index["split"] != "development":
            raise ValueError("This search version expects a development-only index.")
        for filename, expected in index["source_sha256"].items():
            actual = hashlib.sha256((data_dir / filename).read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(f"{filename} changed. Rebuild TF-IDF vectors before searching.")

        fitted = json.loads((data_dir / "idf.json").read_text(encoding="utf-8"))
        self.idf_values = {token: stats["idf"] for token, stats in fitted["terms"].items()}
        self.vectors = index["passages"]
        if ranking_mode == "coverage":
            # Count term presence, including terms with zero IDF whose weights
            # are omitted from sparse vectors. The saved TF source is checked
            # against the index's source hash above.
            counts = json.loads((data_dir / "term_frequencies.json").read_text(encoding="utf-8"))
            self.passage_terms = {
                passage["passage_id"]: set(passage["term_counts"])
                for passage in counts["passages"]
            }
        if len(self.vectors) != index["passage_count"]:
            raise ValueError("The saved vector count is inconsistent.")
        with sqlite3.connect(DATABASE_PATH.as_uri() + "?mode=ro", uri=True) as connection:
            rows = connection.execute("""
                SELECT p.id, p.article_id, p.position, p.text, a.country, a.url
                FROM passages AS p
                JOIN articles AS a ON a.id = p.article_id
                WHERE a.split = 'development'
            """)
            self.passages = {
                pid: {"passage_id": pid, "article_id": aid, "position": position,
                      "text": text, "country": country, "url": url}
                for pid, aid, position, text, country, url in rows
            }
        vector_ids = {record["passage_id"] for record in self.vectors}
        if vector_ids != self.passages.keys() or len(vector_ids) != len(self.vectors):
            raise ValueError("Passages changed. Rebuild TF, IDF, and TF-IDF before searching.")
        if ranking_mode == "coverage" and self.passage_terms.keys() != vector_ids:
            raise ValueError("Coverage term counts do not match the indexed passages.")
        for record in self.vectors:
            passage = self.passages[record["passage_id"]]
            if any(record[key] != passage[key] for key in ("article_id", "country", "position")):
                raise ValueError("Passage metadata changed. Rebuild the search index.")

    def search(self, query, top_k=3):
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        original_tokens = search_tokens(query, getattr(self, "normalization", "none"))
        tokens = original_tokens
        _, _, query_vector = vectorize(Counter(tokens), self.idf_values, tf_mode=self.tf_mode)
        mentions = find_country_mentions(query, self.country_names) if self.country_aware else []
        detected = sorted({mention["country"] for mention in mentions})
        selected = detected[0] if len(detected) == 1 else None
        candidates = self.vectors
        scope_mode = "global"
        reason = "country_aware_disabled"
        if self.country_aware:
            if selected is None:
                reason = "multiple_country_names" if detected else "no_explicit_country_name"
            else:
                candidates = [record for record in self.vectors
                              if self.passages[record["passage_id"]]["country"] == selected]
                scope_mode = "country" if candidates else "unavailable"
                reason = "one_explicit_country_name" if candidates else "country_not_indexed"
        scope = {
            "mode": scope_mode, "reason": reason,
            "detected_countries": detected, "selected_country": selected,
            "candidate_passages": len(candidates),
        }
        scoring_query = query
        removed_mentions = []
        omission_reason = "disabled"
        if self.omit_country_terms:
            omission_reason = "no_single_indexed_country"
            if scope_mode == "country":
                selected_mentions = [mention for mention in mentions if mention["country"] == selected]
                proposed_query = omit_mentions(query, selected_mentions)
                proposed_tokens = search_tokens(proposed_query, getattr(self, "normalization", "none"))
                _, _, proposed_vector = vectorize(Counter(proposed_tokens), self.idf_values,
                                                 tf_mode=self.tf_mode)
                if not proposed_tokens:
                    omission_reason = "no_remaining_tokens"
                elif not proposed_vector:
                    omission_reason = "no_remaining_weighted_terms"
                else:
                    scoring_query = proposed_query
                    tokens = proposed_tokens
                    query_vector = proposed_vector
                    removed_mentions = selected_mentions
                    omission_reason = "applied"
        preparation = {
            "normalization": getattr(self, "normalization", "none"),
            "scoring_query": scoring_query,
            "original_tokens": original_tokens,
            "scoring_tokens": tokens,
            "country_mentions": mentions,
            "omission_enabled": self.omit_country_terms,
            "omission_applied": bool(removed_mentions),
            "omission_reason": omission_reason,
            "removed_mentions": removed_mentions,
        }
        known_terms = set(tokens).intersection(self.idf_values)
        scores = []
        if query_vector:
            for record in candidates:
                cosine = cosine_similarity(query_vector, record["weights"])
                if cosine <= 0:
                    continue
                scored = {"passage_id": record["passage_id"], "score": cosine,
                          "cosine_similarity": cosine}
                if self.ranking_mode == "coverage":
                    terms = self.passage_terms[record["passage_id"]]
                    coverage = query_term_coverage(known_terms, terms)
                    scored.update(score=cosine * coverage, query_term_coverage=coverage,
                                  matched_query_terms=sorted(known_terms.intersection(terms)))
                if scored["score"] > 0:
                    scores.append(scored)
        scores.sort(key=lambda item: (-item["score"], item["passage_id"]))
        results = [
            {"rank": rank, **self.passages[item["passage_id"]], **item}
            for rank, item in enumerate(scores[:top_k], start=1)
        ]
        if scope_mode == "unavailable":
            message = f"{selected} is not indexed in the current development search."
        elif not query_vector:
            message = "No matching terms found in the development vocabulary."
        elif not results:
            message = "No matching passages found."
        else:
            message = f"Returned {len(results)} matching passage(s)."
        return {
            "query": query,
            "tf_mode": self.tf_mode,
            "ranking_mode": self.ranking_mode,
            "country_aware": self.country_aware,
            "retrieval_scope": scope,
            "query_preparation": preparation,
            "known_query_terms": sorted(known_terms),
            "tokens": tokens,
            "ignored_terms": sorted(set(tokens) - self.idf_values.keys()),
            "query_weights": query_vector,
            "searched_passages": len(candidates),
            "indexed_passages": len(self.vectors),
            "message": message,
            "results": results,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="Question or search terms, enclosed in quotes")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--normalization", choices=("none", "snowball"), default="none", help="Optional English stemming; requires the separate log-TF index")
    parser.add_argument("--tf", choices=("raw", "log"), default="raw", help="Passage and query TF weighting")
    parser.add_argument("--ranking", choices=("cosine", "coverage"), default="cosine",
                        help="Pure cosine or cosine multiplied by query-term coverage")
    parser.add_argument("--json", action="store_true", help="Print complete results as JSON")
    parser.add_argument("--country-aware", action="store_true",
                        help="Filter to a single country explicitly named in the query; otherwise search globally")
    parser.add_argument("--omit-country-terms", action="store_true",
                        help="After successful country filtering, omit only country mentions from scoring")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    try:
        response = SearchEngine(tf_mode=args.tf, ranking_mode=args.ranking,
                                country_aware=args.country_aware,
                                omit_country_terms=args.omit_country_terms, normalization=args.normalization).search(args.query, args.top_k)
    except (OSError, ValueError, KeyError, sqlite3.Error) as error:
        parser.exit(1, f"Search failed: {error}\n")
    if args.json:
        print(json.dumps(response, ensure_ascii=False, indent=2))
        return
    print(f"Query: {response['query']}")
    if args.omit_country_terms:
        preparation = response["query_preparation"]
        print(f"Scoring query: {preparation['scoring_query']} | {preparation['omission_reason']}")
    print(f"Tokens: {', '.join(response['tokens']) or '(none)'}")
    if args.country_aware:
        scope = response["retrieval_scope"]
        print(f"Scope: {scope['selected_country'] or 'global'} | "
              f"{scope['candidate_passages']} candidate passages | {scope['reason']}")
    if response["ignored_terms"]:
        print(f"Unknown terms ignored: {', '.join(response['ignored_terms'])}")
    print(response["message"])
    for result in response["results"]:
        if args.ranking == "coverage":
            print(f"\n{result['rank']}. {result['country']} | ranking score: {result['score']:.6f} "
                  f"| cosine: {result['cosine_similarity']:.6f} "
                  f"| coverage: {result['query_term_coverage']:.0%}")
        else:
            print(f"\n{result['rank']}. {result['country']} | cosine similarity: {result['score']:.6f}")
        print(f"Passage ID: {result['passage_id']} | position: {result['position']}")
        print(result["text"])
        print(f"Source: {result['url']}")


if __name__ == "__main__":
    main()
