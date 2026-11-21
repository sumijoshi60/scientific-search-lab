"""Verify/extract the matched BEIR archive and inspect records, without retrieval."""

import csv
import hashlib
import json
import shutil
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results"
EXPECTED_MD5 = "ce62140cb23feb9becf6270d0d1fe6d1"
MEMBERS = {"trec-covid/corpus.jsonl": "corpus.jsonl",
           "trec-covid/queries.jsonl": "queries.jsonl",
           "trec-covid/qrels/test.tsv": "qrels/test.tsv"}


def digest(path, algorithm="sha256"):
    result = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def records(path):
    with path.open() as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError(f"Unexpected blank record: {path.name}:{number}")
            yield json.loads(line)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def main():
    plan = json.loads((ROOT / "plan.json").read_text())
    archive = ROOT / "data/downloads/trec-covid.zip"
    if not archive.exists():
        partial = archive.with_suffix(".zip.part")
        if digest(partial, "md5") != EXPECTED_MD5:
            raise ValueError("Download does not match BEIR's published archive checksum")
        partial.rename(archive)
    if digest(archive, "md5") != EXPECTED_MD5:
        raise ValueError("Archive checksum mismatch")
    manifest = []
    with zipfile.ZipFile(archive) as package:
        files = [i.filename for i in package.infolist() if not i.is_dir()]
        if len(files) != len(set(files)) or set(files) != set(MEMBERS):
            raise ValueError("Unexpected or duplicate archive file members")
        # Explicit destination mapping avoids arbitrary archive-path extraction.
        for member, relative in MEMBERS.items():
            target = RAW / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                with package.open(member) as stream:
                    expected = hashlib.sha256(stream.read()).hexdigest()
                if digest(target) != expected:
                    raise ValueError(f"Existing raw file differs from archive: {relative}")
            else:
                partial = target.with_suffix(target.suffix + ".part")
                with package.open(member) as source, partial.open("wb") as destination:
                    shutil.copyfileobj(source, destination, 1024 * 1024)
                partial.rename(target)
            if target.stat().st_size != package.getinfo(member).file_size:
                raise ValueError("Extracted byte count mismatch")
            manifest.append(dict(archive_member=member, local_path=str(target.relative_to(ROOT)),
                                 bytes=target.stat().st_size, sha256=digest(target)))

    queries = {}
    for row in records(RAW / "queries.jsonl"):
        qid = row["_id"]
        if (not isinstance(qid, str) or not qid or qid in queries
                or not isinstance(row.get("text"), str) or not row["text"].strip()):
            raise ValueError("Invalid/duplicate query record")
        queries[qid] = row
    if len(queries) != 50:
        raise ValueError("Expected all 50 BEIR test queries")

    judgments = defaultdict(dict)
    grades = Counter()
    with (RAW / "qrels/test.tsv").open(newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != ["query-id", "corpus-id", "score"]:
            raise ValueError("Unexpected judgment columns")
        for row in reader:
            qid, did, grade = row["query-id"], row["corpus-id"], int(row["score"])
            if qid not in queries or not did or did in judgments[qid]:
                raise ValueError("Unknown query or duplicate judgment pair")
            judgments[qid][did] = grade
            grades[grade] += 1
    if set(judgments) != set(queries):
        raise ValueError("Queries and judgment membership differ")

    # Choose examples by file order and grade, never by retrieval performance.
    selected = {}
    for qid in ("1", "2"):
        selected[qid] = {}
        for did, grade in judgments[qid].items():
            if grade in (0, 1, 2) and grade not in selected[qid]:
                selected[qid][grade] = did
    wanted = {did for by_grade in selected.values() for did in by_grade.values()}
    example_papers = {}
    ids = set()
    missing = Counter()
    empty_document_ids = []
    lengths = []
    fields = Counter()
    for paper in records(RAW / "corpus.jsonl"):
        did = paper["_id"]
        if not isinstance(did, str) or not did.strip() or did in ids:
            raise ValueError("Invalid/duplicate corpus ID")
        ids.add(did)
        fields.update(paper.keys())
        title, text = paper.get("title"), paper.get("text")
        for name, value in (("title", title), ("text", text)):
            if value is None:
                missing[name + "_null_or_absent"] += 1
            elif not isinstance(value, str):
                raise ValueError("Nontext document field")
            if not (value or "").strip():
                missing[name + "_empty_or_missing"] += 1
        combined = (title or "") + "\n" + (text or "")
        if not combined.strip():
            missing["combined_empty"] += 1
            empty_document_ids.append(did)
        lengths.append(len(combined))
        if did in wanted:
            example_papers[did] = paper
    if len(ids) != 171332:
        raise ValueError("Expected full 171332-paper corpus")
    missing_references = sorted({did for docs in judgments.values() for did in docs} - ids)
    if missing_references:
        raise ValueError(f"Judgments refer to absent papers: {missing_references[:10]}")
    if set(grades) - {-1, 0, 1, 2}:
        raise ValueError(f"Unexpected judgment grades need documented review: {dict(grades)}")
    if set(example_papers) != wanted:
        raise ValueError("Example paper mapping incomplete")

    per_query = []
    for qid in sorted(queries, key=int):
        counts = Counter(judgments[qid].values())
        relevant = sum(count for grade, count in counts.items() if grade >= 1)
        if not relevant:
            raise ValueError("A query has no supplied positive judgment")
        per_query.append(dict(query_id=qid, query=queries[qid]["text"], qrel_rows=sum(counts.values()),
                              judged_papers=sum(count for grade, count in counts.items() if grade >= 0), explicitly_unjudged=counts[-1],
                              not_relevant=counts[0], partially_relevant=counts[1], fully_relevant=counts[2],
                              total_relevant=relevant, theoretical_recall_at_100_ceiling=min(100, relevant) / relevant))
    examples = []
    for qid, by_grade in selected.items():
        for grade in (2, 1, 0):
            if grade not in by_grade:
                continue
            did = by_grade[grade]
            examples.append(dict(query=queries[qid], judgment={"query-id": qid, "corpus-id": did, "score": grade},
                                 paper=example_papers[did],
                                 selection="First judgment of this grade in source-file order for the selected query; no search was run"))
    lengths.sort()
    report = dict(status="PASS: integrity/ID checks; two documented unjudged sentinel rows retained" if grades[-1] else "PASS", inspected_at_utc=datetime.now(timezone.utc).isoformat(),
                  dataset="Matched BEIR trec-covid archive", documents=len(ids), queries=len(queries),
                  qrel_rows=sum(grades.values()), assessed_judgment_rows=sum(count for grade, count in grades.items() if grade >= 0),
                  grade_counts=dict(sorted(grades.items())),
                  unique_judged_papers=len({did for docs in judgments.values() for did, grade in docs.items() if grade >= 0}),
                  documents_referenced_by_any_qrel_row=len({did for docs in judgments.values() for did in docs}),
                  missing_qrel_document_references=0, duplicate_query_ids=0, duplicate_paper_ids=0,
                  duplicate_judgment_pairs=0, corpus_field_record_counts=dict(fields),
                  missing_text_counts={key: missing[key] for key in ["title_empty_or_missing", "text_empty_or_missing", "title_null_or_absent", "text_null_or_absent", "combined_empty"]},
                  empty_combined_text_ids=empty_document_ids,
                  qrel_rows_referencing_empty_combined_text=sum(did in empty_document_ids for docs in judgments.values() for did in docs),
                  combined_text_characters=dict(total=sum(lengths), median=lengths[len(lengths)//2],
                                                p95=lengths[int(.95*(len(lengths)-1))], maximum=max(lengths)),
                  relevant_papers_per_query=dict(minimum=min(r["total_relevant"] for r in per_query),
                                                 maximum=max(r["total_relevant"] for r in per_query),
                                                 queries_with_more_than_100=sum(r["total_relevant"] > 100 for r in per_query)),
                  unjudged_sentinel_rows=[dict(query_id=qid, document_id=did, raw_grade=grade) for qid, docs in judgments.items() for did, grade in docs.items() if grade == -1],
                  unjudged_sentinel_definition="NIST trec_eval qrels format defines -1 as unjudged, not a negative relevance gain",
                  unjudged_sentinel_source="https://github.com/usnistgov/trec_eval/blob/main/formats.c",
                  future_evaluation_policy="Preserve raw qrels unchanged. Omit -1 entries from the nonnegative assessment map; retain retrieved papers at their ranks with zero credit under the unjudged policy. Do not relabel them as judged grade 0.",
                  query_field_policy="Use packaged text; retain metadata.query and metadata.narrative as metadata only",
                  id_policy="Keep query IDs and alphanumeric corpus IDs as strings; join qrel query-id to query _id and qrel corpus-id to paper _id",
                  no_model_built=True, no_search_or_relevance_evaluation_run=True,
                  preparation_followup="Missing text is not a reason to silently remove records. Fit vocabulary/IDF only after discussing the build step; handle empty paper vectors explicitly.")
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "data_validation.json", report)
    write_json(OUT / "linked_examples.json", examples)
    write_json(OUT / "download_manifest.json", dict(
        url=plan["dataset"]["official_package"], expected_md5=EXPECTED_MD5,
        actual_md5=digest(archive, "md5"), archive_sha256=digest(archive),
        archive_bytes=archive.stat().st_size, archive_members=manifest,
        inspection_code_sha256=digest(Path(__file__))))
    with (OUT / "query_judgment_counts.tsv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_query[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(per_query)
    print(json.dumps(report, indent=2))
    print("LINKED EXAMPLES:")
    print(json.dumps([dict(query_id=e["query"]["_id"], query=e["query"]["text"], **e["judgment"],
                           title=e["paper"]["title"], abstract_excerpt=(e["paper"].get("text") or "")[:700]) for e in examples], indent=2))


if __name__ == "__main__":
    main()
