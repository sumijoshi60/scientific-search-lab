"""Evaluate development search and save results for manual review.

Create a run: python3 evaluate.py --run-id baseline_001
After editing review_status and relevance in a COPY of a run, calculate its
metrics without rerunning search:
    python3 evaluate.py --rescore path/to/review_copy.json
Legacy binary runs are migrated on rescore; their old incorrect results require
reclassification rather than being silently assigned a relevance label.
Existing run files are never overwritten.
"""

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3

from create_database import DATABASE_PATH, PROJECT_DIR
from search import SearchEngine


QUESTIONS_PATH = PROJECT_DIR / "data" / "development_questions.json"
OUTPUT_DIR = PROJECT_DIR / "data" / "evaluations"
RELEVANCE_LABELS = {"direct_answer", "partially_relevant", "irrelevant"}


def success_at(results, k):
    """A known success is True; unresolved outcomes are None; otherwise False."""
    considered = results[:k]
    if any(result["relevance"] == "direct_answer" for result in considered):
        return True
    if any(result["review_status"] == "pending" for result in considered):
        return None
    return False


def update_metrics(questions):
    """Validate saved judgments and compute metrics, without reranking anything."""
    if not questions:
        raise ValueError("An evaluation needs at least one question.")
    if len({q["question_id"] for q in questions}) != len(questions):
        raise ValueError("Evaluation question IDs must be unique.")
    pending = 0
    relevance_counts = Counter({label: 0 for label in sorted(RELEVANCE_LABELS)})
    for question in questions:
        results = question["results"]
        if len(results) > 3:
            raise ValueError("This evaluator expects at most three results per question.")
        for rank, result in enumerate(results, start=1):
            status = result["review_status"]
            relevance = result["relevance"]
            if result["rank"] != rank or status not in {"pending", "reviewed"}:
                raise ValueError("Invalid rank or review status in saved results.")
            if status == "pending" and relevance is not None:
                raise ValueError("Pending results must have relevance null.")
            if status == "reviewed" and relevance not in RELEVANCE_LABELS:
                raise ValueError("Reviewed results need a valid relevance label.")
            if result["passage_id"] in question["supporting_passage_ids"]:
                if status != "reviewed" or relevance != "direct_answer":
                    raise ValueError("A verified supporting passage must be a reviewed direct answer.")
                result["review_source"] = "supporting_passage_ids"
            elif status == "pending":
                result["review_source"] = None
            else:
                if result.get("review_source") != "reused_review":
                    result["review_source"] = "manual_review"
            pending += status == "pending"
            if status == "reviewed":
                relevance_counts[relevance] += 1
        question["top_1_success"] = success_at(results, 1)
        question["top_3_success"] = success_at(results, 3)
    complete = pending == 0
    total = len(questions)
    top_1 = sum(q["top_1_success"] is True for q in questions)
    top_3 = sum(q["top_3_success"] is True for q in questions)
    return {
        "total_questions": total,
        "questions_without_results": sum(not q["results"] for q in questions),
        "pending_passage_reviews": pending,
        "review_complete": complete,
        "relevance_counts": dict(relevance_counts),
        "verified_top_1_successes": top_1,
        "verified_top_3_successes": top_3,
        "top_1_success_rate": top_1 / total if complete else None,
        "top_3_success_rate": top_3 / total if complete else None,
    }


def migrate_legacy_run(original):
    """Copy a v1 run to v2 without guessing partial relevance from 'incorrect'."""
    run = deepcopy(original)
    version = run.get("schema_version", 1)
    if version == 2:
        return run
    if version != 1:
        raise ValueError(f"Unsupported evaluation schema: {version}")
    for question in run["questions"]:
        for result in question["results"]:
            judgment = result.pop("judgment")
            source = result.pop("judgment_source", None)
            if judgment not in {"correct", "incorrect", "needs_review"}:
                raise ValueError("Unknown legacy judgment.")
            verified = judgment == "correct"
            result["review_status"] = "reviewed" if verified else "pending"
            result["relevance"] = "direct_answer" if verified else None
            result["review_source"] = (source or "manual_review") if verified else None
            if judgment == "incorrect":
                result["previous_review"] = {
                    "judgment": judgment,
                    **{key: result.pop(key) for key in (
                        "review_notes", "reviewed_at", "verification_method"
                    ) if key in result},
                }
    run["schema_version"] = 2
    run["label_migration"] = {
        "from_schema_version": 1,
        "policy": "correct becomes reviewed/direct_answer; other legacy results require relevance review",
    }
    run["settings"]["judgment_policy"] = (
        "Separate review status and relevance; only direct_answer counts toward answer success"
    )
    run["summary"] = update_metrics(run["questions"])
    return run


def validate_questions(questions, passages):
    if not isinstance(questions, list) or not questions:
        raise ValueError("The question file must contain a nonempty list.")
    if len({q["id"] for q in questions}) != len(questions):
        raise ValueError("Question IDs must be unique.")
    for question in questions:
        for field in ("id", "country", "category", "question", "expected_answer"):
            if not isinstance(question[field], str) or not question[field].strip():
                raise ValueError(f"Invalid question field: {field}")
        support = question["supporting_passage_ids"]
        if not isinstance(support, list) or not support or len(set(support)) != len(support):
            raise ValueError("Each question needs distinct verified supporting passage IDs.")
        for passage_id in support:
            passage = passages.get(passage_id)
            if type(passage_id) is not int or not passage or passage["country"] != question["country"]:
                raise ValueError(f"Invalid development support for {question['id']}: {passage_id}")


def evaluate_questions(engine, questions):
    """Search only question text; labels are used afterward for judgments."""
    validate_questions(questions, engine.passages)
    evaluated = []
    for question in questions:
        response = engine.search(question["question"], top_k=3)
        results = []
        for result in response["results"]:
            verified = result["passage_id"] in question["supporting_passage_ids"]
            results.append({
                **result,
                "review_status": "reviewed" if verified else "pending",
                "relevance": "direct_answer" if verified else None,
                "review_source": "supporting_passage_ids" if verified else None,
            })
        evaluated.append({
            "question_id": question["id"],
            "country": question["country"],
            "category": question["category"],
            "question": question["question"],
            "expected_answer": question["expected_answer"],
            "supporting_passage_ids": question["supporting_passage_ids"],
            "query_tokens": response["tokens"],
            "ignored_terms": response["ignored_terms"],
            "search_message": response["message"],
            "retrieval_scope": response.get("retrieval_scope"),
            "query_preparation": response.get("query_preparation"),
            "results": results,
        })
    return evaluated


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reuse_reviews(questions, reference):
    """Reuse semantic judgments only for unchanged question-answer-text pairs."""
    if reference.get("schema_version") != 2:
        raise ValueError("Review reuse requires a version 2 evaluation.")
    update_metrics(reference["questions"])
    cache = {}
    for question in reference["questions"]:
        for result in question["results"]:
            if result["review_status"] == "reviewed":
                key = (question["question"], question["expected_answer"],
                       result["passage_id"], result["text"])
                cache[key] = result
    reused = 0
    for question in questions:
        for result in question["results"]:
            key = (question["question"], question["expected_answer"],
                   result["passage_id"], result["text"])
            previous = cache.get(key)
            if result["review_status"] == "pending" and previous is not None:
                result["review_status"] = "reviewed"
                result["relevance"] = previous["relevance"]
                result["review_source"] = "reused_review"
                result["review_reused_from"] = reference["run_id"]
                for field in ("review_notes", "reviewed_at", "verification_method"):
                    if field in previous:
                        result[field] = previous[field]
                reused += 1
    return reused


def source_name(path):
    """Use project-relative provenance paths when possible."""
    try:
        return str(path.relative_to(PROJECT_DIR))
    except ValueError:
        return str(path)


def create_run(run_id, tf_mode="raw", reuse_path=None, ranking_mode="cosine", questions_path=None,
               country_aware=False, omit_country_terms=False, normalization="none"):
    selected_questions = Path(questions_path or QUESTIONS_PATH).resolve()
    questions = json.loads(selected_questions.read_text(encoding="utf-8"))
    normalization_options = {"normalization": normalization} if normalization != "none" else {}
    engine = SearchEngine(tf_mode=tf_mode, ranking_mode=ranking_mode, country_aware=country_aware,
                          omit_country_terms=omit_country_terms, **normalization_options)
    evaluated = evaluate_questions(engine, questions)
    reference = None
    if reuse_path is not None:
        prior = json.loads(reuse_path.read_text(encoding="utf-8"))
        reused = reuse_reviews(evaluated, prior)
        reference = {
            "run_id": prior["run_id"], "source_sha256": file_hash(reuse_path),
            "reused_judgments": reused, "summary": prior["summary"],
        }
    artifact_dir = engine.index_path.parent if normalization == "snowball" else PROJECT_DIR / "data"
    source_files = [
        selected_questions, DATABASE_PATH,
        PROJECT_DIR / "search.py", PROJECT_DIR / "preprocess.py",
        PROJECT_DIR / "build_tfidf.py", PROJECT_DIR / "evaluate.py",
        engine.index_path,
        artifact_dir / "idf.json",
        artifact_dir / "vocabulary.json",
        artifact_dir / "term_frequencies.json",
    ]
    if normalization == "snowball":
        source_files.extend([PROJECT_DIR / "normalization.py", PROJECT_DIR / "build_stem_index.py", PROJECT_DIR / "requirements.txt"])
    if country_aware:
        source_files.append(PROJECT_DIR / "countries.txt")
    return {
        "schema_version": 2,
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "question_set": {
            "path": source_name(selected_questions),
            "sha256": file_hash(selected_questions),
            "question_count": len(questions),
        },
        "settings": {
            "split": "development", "tf": "logarithmic" if tf_mode == "log" else "raw_count",
            "tf_formula": "1 + ln(count), zero when absent" if tf_mode == "log" else "count",
            "idf": "ln(N / df)",
            "normalization": "L2", "similarity": "cosine", "top_k": 3,
            "ranking": ranking_mode,
            "ranking_formula": ("cosine_similarity * unique_known_query_term_coverage"
                                if ranking_mode == "coverage" else "cosine_similarity"),
            "coverage_definition": ("Unique known query terms present in the passage / unique known query terms"
                                    if ranking_mode == "coverage" else None),
            "indexed_passages": len(engine.vectors),
            "retrieval": "country_aware" if country_aware else "global",
            "country_detection": ("Whole country-name words from query only; no aliases; "
                                  "single-country filter, otherwise global") if country_aware else None,
            "token_normalization": normalization,
            "stemmer_package": "snowballstemmer==3.1.1" if normalization == "snowball" else None,
            "omit_country_terms": omit_country_terms,
            "query_preparation_policy": ("Remove matched country-name spans only after indexed single-country filtering; "
                                         "keep original query if no weighted terms remain") if omit_country_terms else "Original query",
            "judgment_policy": "Separate review status and relevance; only direct_answer counts toward answer success",
        },
        "source_sha256": {
            source_name(path): file_hash(path) for path in source_files
        },
        "questions": evaluated,
        "review_reference": reference,
        "summary": update_metrics(evaluated),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", help="New output name; defaults to baseline_001 for a new search")
    parser.add_argument("--rescore", type=Path, help="Recompute metrics from saved reviews; migrate v1 labels if needed, without searching")
    parser.add_argument("--normalization", choices=("none", "snowball"), default="none")
    parser.add_argument("--tf", choices=("raw", "log"), default="raw")
    parser.add_argument("--ranking", choices=("cosine", "coverage"), default="cosine")
    parser.add_argument("--reuse-reviews", type=Path, help="Reuse reviewed question-passage pairs from a version 2 run")
    parser.add_argument("--questions", type=Path, help="Question JSON file; defaults to data/development_questions.json")
    parser.add_argument("--country-aware", action="store_true", help="Enable query-derived country filtering")
    parser.add_argument("--omit-country-terms", action="store_true", help="Omit matched country mentions from scoring after filtering")
    args = parser.parse_args()
    if args.rescore and (args.normalization != "none" or args.tf != "raw" or args.ranking != "cosine" or args.reuse_reviews is not None or args.questions is not None or args.country_aware or args.omit_country_terms):
        parser.error("--rescore uses saved results; do not combine it with retrieval, question selection, ranking, TF, or review-reuse options.")
    run_id = args.run_id or (args.rescore.stem + "_reviewed" if args.rescore else (
        f"{args.tf}_tf_coverage_001" if args.ranking == "coverage" else (
            "log_tf_001" if args.tf == "log" else "baseline_001"
        )
    ))
    if args.country_aware and args.run_id is None and not args.rescore:
        run_id = "country_aware_" + run_id
    if args.omit_country_terms and args.run_id is None and not args.rescore:
        run_id = "country_query_" + run_id
    if args.normalization != "none" and args.run_id is None and not args.rescore:
        run_id = args.normalization + "_" + run_id
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_id):
        parser.error("Use letters, digits, underscores, or hyphens in the run ID.")
    output = OUTPUT_DIR / f"{run_id}.json"
    if output.exists():
        parser.error(f"Run already exists: {output}. Choose a different --run-id.")
    try:
        if args.rescore:
            source = args.rescore.resolve()
            run = migrate_legacy_run(json.loads(source.read_text(encoding="utf-8")))
            if run["settings"]["split"] != "development" or run["settings"]["top_k"] != 3:
                raise ValueError("Expected a development evaluation with top_k 3.")
            run["parent_run_id"] = run["run_id"]
            run["review_source_sha256"] = file_hash(source)
            run["run_id"] = run_id
            run["reviewed_at"] = datetime.now(timezone.utc).isoformat()
            run["summary"] = update_metrics(run["questions"])
        else:
            run = create_run(run_id, tf_mode=args.tf, reuse_path=args.reuse_reviews,
                             ranking_mode=args.ranking, questions_path=args.questions,
                             country_aware=args.country_aware,
                             omit_country_terms=args.omit_country_terms, normalization=args.normalization)
        rendered = json.dumps(run, ensure_ascii=False, indent=2) + "\n"
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            stream.write(rendered)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
        parser.exit(1, f"Evaluation failed: {error}\n")
    summary = run["summary"]
    print(f"Saved: {output}")
    print(f"{summary['total_questions']} questions; {summary['pending_passage_reviews']} passage reviews pending.")
    if summary["review_complete"]:
        print(f"Top-1: {summary['top_1_success_rate']:.1%}; Top-3: {summary['top_3_success_rate']:.1%}")
    else:
        print("Final success rates are unset until all passage judgments are complete.")


if __name__ == "__main__":
    main()
