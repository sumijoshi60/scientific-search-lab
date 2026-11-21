"""Build an auditable draft from explicit agent review decisions; never edit raw data."""

import csv
import hashlib
import json
from collections import Counter, deque
from pathlib import Path

from compare_queries import jaccard, load_inputs, words


ROOT = Path(__file__).resolve().parent
REVIEW = ROOT / "results" / "query_overlap"
OUT = ROOT / "results" / "draft_split"


def reach_from_final(graph, final):
    paths = {key: [key] for key in sorted(final, key=int)}
    queue = deque(paths)
    while queue:
        node = queue.popleft()
        for neighbor in sorted(graph[node], key=int):
            if neighbor not in paths:
                paths[neighbor] = paths[node] + [neighbor]
                queue.append(neighbor)
    return paths


def main():
    queries, splits = load_inputs(ROOT / "data" / "raw")
    original = json.loads((REVIEW / "summary.json").read_text())
    # Check the reviewed query inputs only; adding corpus data does not alter the split.
    raw_hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                  for name in original["input_sha256"]}
    if raw_hashes != original["input_sha256"]:
        raise ValueError("Raw inputs changed since screening; repeat the review.")
    queues = ["review_queue.json", "within_train_queue.json", "within_train_followup_queue.json"]
    rows = []
    for name in queues:
        for row in json.loads((REVIEW / name).read_text()):
            cross = "train_id" in row
            left = row["train_id"] if cross else row["left_id"]
            right = row["test_id"] if cross else row["right_id"]
            rows.append(dict(review_index=row["review_index"], left_id=left, right_id=right,
                             left_split="train", right_split="test" if cross else "train",
                             jaccard=float(row["jaccard"]), left_text=queries[left], right_text=queries[right]))
    decisions = {}
    for line in (REVIEW / "agent_decisions.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            index, decision, reason = line.split("|", 2)
            if int(index) in decisions or decision not in ("R", "U", "D") or not reason:
                raise ValueError("Duplicate or invalid decision")
            decisions[int(index)] = (decision, reason)
    if len(rows) != len(decisions) or {row["review_index"] for row in rows} != set(decisions):
        raise ValueError("Every queued pair must have exactly one decision.")
    graphs = {mode: {key: set() for key in queries} for mode in ("confirmed", "conservative")}
    for row in rows:
        left, right = row["left_id"], row["right_id"]
        if left not in splits["train"] or right not in splits[row["right_split"]]:
            raise ValueError("Incorrect split membership in queue")
        if abs(row["jaccard"] - jaccard(set(words(queries[left])), set(words(queries[right])))) > 1e-12:
            raise ValueError("Saved similarity score disagrees with input text")
        decision, reason = decisions[row["review_index"]]
        row.update(decision={"R": "related", "U": "uncertain", "D": "different"}[decision],
                   reason=reason, reviewer="Codex agent; external review pending")
        for mode in graphs:
            if decision == "R" or (mode == "conservative" and decision == "U"):
                graphs[mode][left].add(right)
                graphs[mode][right].add(left)
    cross_rows = [r for r in rows if r["right_split"] == "test"]
    if {r["right_id"] for r in cross_rows} != splits["test"]:
        raise ValueError("Each final query must have a closest-pair review.")
    with (REVIEW / "review_candidates.tsv").open() as stream:
        original_candidates = {(r["train_id"], r["test_id"]) for r in csv.DictReader(stream, delimiter="\t")}
    if not original_candidates <= {(r["left_id"], r["right_id"]) for r in cross_rows}:
        raise ValueError("A screening candidate lacks review.")
    confirmed_paths = reach_from_final(graphs["confirmed"], splits["test"])
    conservative_paths = reach_from_final(graphs["conservative"], splits["test"])
    held = splits["train"] & conservative_paths.keys()
    development = splits["train"] - held
    confirmed_held = splits["train"] & confirmed_paths.keys()
    uncertain_held = held - confirmed_held
    roles = {"development": development, "final": splits["test"], "set_aside": held}
    assert set.union(*roles.values()) == set(queries)
    assert sum(map(len, roles.values())) == len(queries)
    assert not development & splits["test"] and not held & development
    # Every reviewed related/uncertain path touching final is excluded from development.
    assert not development & conservative_paths.keys()
    # Check whether the propagation scan needs another iteration at its declared cutoff.
    tokens = {k: set(words(v)) for k, v in queries.items()}
    reviewed_train_pairs = {frozenset((r["left_id"], r["right_id"])) for r in rows if r["right_split"] == "train"}
    outstanding = [(a, b) for a in sorted(development, key=int) for b in sorted(held, key=int)
                   if jaccard(tokens[a], tokens[b]) >= .5 and frozenset((a, b)) not in reviewed_train_pairs]
    if outstanding:
        raise ValueError(f"Unreviewed within-train propagation candidates: {outstanding}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "split_ids.json").write_text(json.dumps({k: sorted(v, key=int) for k, v in roles.items()}, indent=2) + "\n")
    with (OUT / "reviewed_pairs.tsv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    with (OUT / "query_manifest.tsv").open("w", newline="") as stream:
        fields = ["query_id", "original_split", "draft_role", "reason", "review_path_from_final", "text"]
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for role, keys in roles.items():
            for key in sorted(keys, key=int):
                reason = {"final": "Preserved official test query", "development": "No reviewed related/uncertain path to final found",
                          "set_aside": "Related claim family reaches final" if key in confirmed_held else "Precaution: uncertain link reaches final"}[role]
                path = confirmed_paths.get(key, conservative_paths.get(key, []))
                writer.writerow(dict(query_id=key, original_split="test" if key in splits["test"] else "train",
                                     draft_role=role, reason=reason,
                                     review_path_from_final=" -> ".join(path), text=queries[key]))
    # Confirmed textual families are distinct from uncertain precautionary links.
    families, visited = [], set()
    for key in sorted(queries, key=int):
        if key in visited or not graphs["confirmed"][key]:
            continue
        component, pending = set(), [key]
        while pending:
            member = pending.pop()
            if member not in component:
                component.add(member)
                pending.extend(graphs["confirmed"][member] - component)
        visited.update(component)
        families.append(dict(family_id=f"F{len(families)+1:03d}", query_ids=sorted(component, key=int),
                             touches_final=bool(component & splits["test"])))
    (OUT / "confirmed_textual_families.json").write_text(json.dumps(families, indent=2) + "\n")
    summary = dict(status="Working draft: user clarified Linear checkpoints are guidance; review deferred until the end",
                   counts={k: len(v) for k, v in roles.items()},
                   set_aside_confirmed_related=len(confirmed_held), set_aside_uncertain=len(uncertain_held),
                   pairs_reviewed=len(rows), cross_split_pairs_reviewed=len(cross_rows),
                   within_train_pairs_reviewed=len(rows)-len(cross_rows),
                   decisions=dict(Counter(r["decision"] for r in rows)),
                   confirmed_textual_families=len(families),
                   checks="All IDs accounted for exactly once; official test unchanged; all 156 candidates and each test query's closest train match reviewed; raw hashes unchanged; no reviewed related/uncertain path crosses development/final; no outstanding >=0.50 within-train propagation candidates.",
                   limitations="Agent text review, not independent human validation or verified common-source provenance. Word overlap and top-one coverage can miss paraphrases. Uncertain links are precautionary exclusions. Retained development queries are not certified unrelated.",
                   retrieval_evaluation_run=False, input_sha256=raw_hashes,
                   review_sha256={name: hashlib.sha256((REVIEW/name).read_bytes()).hexdigest()
                                  for name in queues + ["agent_decisions.txt"]})
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
