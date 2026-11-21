"""One frozen filtered/weaker Rocchio experiment; never overwrite earlier runs."""

import csv
import gc
import json
import math
from datetime import datetime, timezone
from importlib.metadata import version
from time import perf_counter

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from build_full_indexes import matrix_hash
from evaluation_support import ROOT, LABELS, clusters, library_metrics, paired, read_inputs, sha, write_json, write_tsv
from rocchio import load_rocchio
from rocchio_filtered import FilteredRocchioRanker, load_filtered
from run_rocchio import read_saved, validate, peak


OUT = ROOT/"results/rocchio_filtered"
PARAMETERS = dict(feedback_documents=5, expansion_terms=20, alpha=1.0, beta=0.2)


def main():
    if OUT.exists():
        raise FileExistsError("Refusing to overwrite filtered Rocchio experiment")
    protected = dict(json.loads((ROOT/"results/rocchio/protocol.json").read_text())["protected_sha256"])
    for folder, manifest in [(ROOT/"results/rocchio", "artifact_manifest.json"),
                             (ROOT, "results/interface_rocchio_manifest.json")]:
        path = folder/manifest
        for name, expected in json.loads(path.read_text()).items():
            protected[str((folder/name).relative_to(ROOT.parent))] = expected
        protected[str(path.relative_to(ROOT.parent))] = sha(path)
    assert all(sha(ROOT.parent/p) == h for p, h in protected.items()), "Protected inputs changed"
    source_paths = [ROOT/p for p in ["rocchio_filtered.py", "run_rocchio_filtered.py", "test_rocchio_filtered.py",
                                     "evaluation_support.py", "rocchio.py", "tfidf_pipeline.py"]]
    sources = {str(p.relative_to(ROOT.parent)): sha(p) for p in source_paths}
    OUT.mkdir()
    write_json(OUT/"stop_words.json", sorted(ENGLISH_STOP_WORDS))
    original_spec = json.loads((ROOT/"results/rocchio/model_spec.json").read_text())
    spec = dict(kind="filtered_positive_only_rocchio_prf", parameters=PARAMETERS,
                base_model=original_spec["base_model"], base_model_sha256=original_spec["base_model_sha256"],
                corpus_sha256=original_spec["corpus_sha256"],
                original_spec_sha256=sha(ROOT/"results/rocchio/model_spec.json"),
                stop_words_file="stop_words.json", stop_words_sha256=sha(OUT/"stop_words.json"),
                source_sha256=sources)
    write_json(OUT/"model_spec.json", spec)
    write_json(OUT/"protocol.json", dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),
               authorization="User requested separate filtered/common-word and weaker-feedback Rocchio comparison",
               status="Exploratory follow-up on already inspected 50 queries; no independent final test",
               parameters=PARAMETERS, gamma=0, stop_words_count=len(ENGLISH_STOP_WORDS),
               filtering="Frozen sklearn English stop words plus length <=1, removed from feedback only, including feedback contributions on original stop-word features. Original query untouched.",
               selection="Same top 5 positive original results; top 20 allowed novel centroid features; ties by term string. No deduplication, semantic selection or qrels in retrieval.",
               update="L2 normalize original query plus 0.2 times filtered, retained centroid. No corpus refit.",
               assessment="All 50 queries/full 171332 corpus; same supplied qrels and established library; linear graded nDCG@10, Recall@100, MRR@10. Raw -1 omitted as unjudged.",
               timing="Same loaded baseline, one synthetic warmup per method, rotate three method orders by query; total retrieval includes feedback/traces and result assembly, excludes load/save/evaluation.",
               uncertainty="5000 paired query bootstrap draws seed 20261116. Exploratory/unadjusted; shared-paper dependence may invalidate independent-query assumptions.",
               scope="One configuration, no sweep; two changes combined, so no causal attribution to either change alone.",
               protected_sha256=protected, source_sha256=sources,
               versions={n: version(n) for n in ["numpy", "scipy", "scikit-learn", "joblib", "ir-measures", "pytrec-eval-terrier"]}))
    queries = sorted([json.loads(l) for l in (ROOT/"data/raw/queries.jsonl").read_text().splitlines()], key=lambda q:int(q["_id"]))
    assert len(queries) == len({q["_id"] for q in queries}) == 50
    write_json(OUT/"queries.json", queries)
    print("Loading verified baseline; qrels not loaded during retrieval", flush=True)
    old = load_rocchio()
    base = old.base
    filtered = FilteredRocchioRanker(base, **PARAMETERS, stop_words=json.loads((OUT/"stop_words.json").read_text()))
    before_matrix = matrix_hash(base.matrix)
    assert before_matrix == json.loads((ROOT/"data/index/baseline/build_config.json").read_text())["matrix_sha256"]
    names = ["baseline", "rocchio", "filtered"]
    methods = dict(baseline=base, rocchio=old, filtered=filtered)
    runs, timing = {n:{} for n in names}, {n:{} for n in names}
    traces = {}
    ids = set(base.ids)
    assert len(ids) == 171332
    references = {"baseline": read_saved(ROOT/"results/rocchio/baseline_control"),
                  "rocchio": read_saved(ROOT/"results/rocchio/rocchio")}
    for method in methods.values():
        method.search("virus weather temperature", 100)
    for i, q in enumerate(queries):
        qid = q["_id"]
        for n in names[i%3:] + names[:i%3]:
            tick = perf_counter()
            if n == "filtered":
                rows, trace = filtered.search_with_trace(q["text"], 100)
                traces[qid] = trace
            else:
                rows = methods[n].search(q["text"], 100)
            timing[n][qid] = (perf_counter()-tick)*1000
            validate(rows, ids)
            runs[n][qid] = [(r["document_id"], r["score"]) for r in rows]
            if n in references:
                assert [d for d,_ in runs[n][qid]] == [d for d,_ in references[n][qid]]
                assert all(math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12) for (_,a),(_,b) in zip(runs[n][qid], references[n][qid]))
        assert [d["document_id"] for d in traces[qid]["feedback_documents"]] == [d for d,_ in references["baseline"][qid][:5]]
        assert all(not filtered.blocked(t["term"]) for t in traces[qid]["added_terms"])
        if (i+1)%10 == 0:
            print(f"Retrieved {i+1}/50 queries, all three methods", flush=True)
    assert before_matrix == matrix_hash(base.matrix), "Document matrix mutated"
    for n in names:
        folder = OUT/n
        folder.mkdir()
        write_tsv(folder/"rankings.tsv", [dict(query_id=q["_id"], document_id=d, rank=i, score=format(s,'.17g'))
                  for q in queries for i,(d,s) in enumerate(runs[n][q["_id"]],1)], ["query_id","document_id","rank","score"])
        assert read_saved(folder) == runs[n]
    (OUT/"feedback_traces.jsonl").write_text(''.join(json.dumps(dict(query_id=q["_id"], **traces[q["_id"]]))+'\n' for q in queries))
    del methods, filtered, old, base, method
    gc.collect()
    print("Replaying filtered rankings and expansions after verified reload", flush=True)
    restored = load_filtered()
    for q in queries:
        rows, trace = restored.search_with_trace(q["text"], 100)
        assert [(r["document_id"],r["score"]) for r in rows] == runs["filtered"][q["_id"]]
        assert trace["added_terms"] == traces[q["_id"]]["added_terms"]
        assert trace["feedback_documents"] == traces[q["_id"]]["feedback_documents"]
    assert matrix_hash(restored.base.matrix) == before_matrix
    del restored
    gc.collect()
    print("Evaluating stored rankings against supplied judgments", flush=True)
    assessed, judgments, skipped = read_inputs()
    assert assessed == queries
    assert all(not (set(docs)-ids) for docs in judgments.values())
    groups = clusters(queries, judgments)
    scores, summaries, detail = {}, {}, {}
    for n in names:
        ordered = {qid:[d for d,_ in ranked] for qid, ranked in runs[n].items()}
        scores[n], means = library_metrics(judgments, ordered)
        details = []
        for q in queries:
            qid = q["_id"]
            relevant = {d for d,g in judgments[qid].items() if g>=1}
            docs = ordered[qid]
            details.append(dict(query_id=qid, query=q["text"], **scores[n][qid], latency_ms=timing[n][qid],
                                first_relevant_rank=next((i for i,d in enumerate(docs,1) if d in relevant), None),
                                relevant_found_top10=len(set(docs[:10]) & relevant),
                                unjudged_top10=sum(d not in judgments[qid] for d in docs[:10])))
        detail[n] = {d["query_id"]:d for d in details}
        write_tsv(OUT/n/"per_query.tsv", details)
        summaries[n] = dict(metrics={label: means[key] for label,key in LABELS.items()},
                            queries=50, documents=171332, ranking_rows=sum(map(len,runs[n].values())),
                            latency_ms=dict(mean=float(np.mean(list(timing[n].values()))),
                                            median=float(np.median(list(timing[n].values()))),
                                            p95=float(np.quantile(list(timing[n].values()),.95))),
                            no_relevant_top10=sum(d["relevant_found_top10"]==0 for d in details),
                            relevant_first=sum(d["first_relevant_rank"]==1 for d in details))
        write_json(OUT/n/"summary.json", summaries[n])
    comparisons = {ref:{label:paired([scores["filtered"][q["_id"]][key]-scores[ref][q["_id"]][key] for q in queries],groups)
                        for label,key in LABELS.items()} for ref in ["baseline","rocchio"]}
    for ref in ["baseline","rocchio"]:
        write_tsv(OUT/f"paired_vs_{ref}.tsv", [dict(query_id=q["_id"], **{label:scores["filtered"][q["_id"]][key]-scores[ref][q["_id"]][key] for label,key in LABELS.items()}) for q in queries])
    assert all(sha(ROOT.parent/p) == h for p,h in protected.items()), "Protected artifact changed"
    assert all(sha(ROOT.parent/p) == h for p,h in sources.items()), "Experiment source changed"
    result = dict(status="COMPLETE", exploratory=True, models=summaries, comparisons=comparisons,
                  protected_files_unchanged=len(protected), shared_paper_clusters=len(groups),
                  ignored_unjudged_sentinel_rows=len(skipped), peak_RSS_MiB=peak()/2**20,
                  baseline_and_original_rocchio_reproduced=True, all_filtered_rankings_and_terms_replayed=True,
                  original_matrix_unchanged=True, library_direct_arithmetic_agreement=True,
                  no_qrels_loaded_until_after_retrieval=True, no_parameter_sweep=True,
                  completed_at_utc=datetime.now(timezone.utc).isoformat())
    write_json(OUT/"comparison.json", result)
    write_tsv(OUT/"leaderboard.tsv", [dict(method=n, **summaries[n]["metrics"], mean_latency_ms=summaries[n]["latency_ms"]["mean"]) for n in names])
    # Illustrate the discussed queries plus observed largest gains/losses vs baseline.
    ordered_ids = sorted(detail["filtered"], key=lambda q:scores["filtered"][q]["nDCG@10"]-scores["baseline"][q]["nDCG@10"])
    selected = list(dict.fromkeys(["33","43",ordered_ids[0],ordered_ids[-1]]))
    wanted = {d for n in names for q in selected for d,_ in runs[n][q][:10]}
    for n in names:
        for q in selected:
            first = detail[n][q]["first_relevant_rank"]
            if first:
                wanted.add(runs[n][q][first-1][0])
    papers = {}
    for line in (ROOT/"data/raw/corpus.jsonl").open():
        p = json.loads(line)
        if p["_id"] in wanted:
            papers[p["_id"]] = p
    examples = []
    for qid in selected:
        case = dict(query_id=qid, query=detail["filtered"][qid]["query"],
                    added_terms=traces[qid]["added_terms"], filtered_feedback_terms=traces[qid]["filtered_feedback_terms"], models={})
        for n in names:
            first = detail[n][qid]["first_relevant_rank"]
            doc = runs[n][qid][first-1][0] if first else None
            case["models"][n] = dict(**detail[n][qid], first_relevant_id=doc,
                 first_relevant_title=papers[doc]["title"] if doc else None,
                 top10=[dict(rank=i, document_id=d, title=papers[d]["title"], score=s,
                             supplied_grade=judgments[qid].get(d)) for i,(d,s) in enumerate(runs[n][qid][:10],1)])
        examples.append(case)
    write_json(OUT/"examples.json", examples)
    lines = ["# Filtered, weaker Rocchio: exploratory comparison", "",
             "One configuration: frozen English stop words and single-letter fragments removed from feedback; beta 0.2 instead of 0.5. Original query, full corpus and first five feedback papers unchanged. No refit, deduplication, sweep or judgment-based feedback.", "",
             "| Method | nDCG@10 | Recall@100 | MRR@10 | Mean retrieval ms |", "|---|---:|---:|---:|---:|"]
    for n in names:
        m=summaries[n]
        lines.append(f"| {n} | {m['metrics']['nDCG@10']:.6f} | {m['metrics']['Recall@100']:.6f} | {m['metrics']['MRR@10']:.6f} | {m['latency_ms']['mean']:.1f} |")
    lines += ["", "## Paired differences: filtered minus reference", ""]
    for ref, metrics in comparisons.items():
        for label, c in metrics.items():
            lines.append(f"- Versus {ref}, {label}: {c['mean_delta']:+.6f}; query-bootstrap 95% interval {c['query_paired_percentile_95']}; {c['wins']} wins / {c['ties']} ties / {c['regressions']} losses.")
    lines += ["", "## Actual examples", ""]
    for case in examples:
        lines += [f"Query {case['query_id']}: {case['query']}", "",
                  "Added: " + ', '.join(t['term'] for t in case['added_terms']) + ".", ""]
        for n in names:
            d=case['models'][n]
            lines.append(f"- {n}: nDCG@10 {d['nDCG@10']:.6f}; first judged-relevant rank {d['first_relevant_rank']}; {d['first_relevant_title']}.")
        lines.append("")
    lines += ["## Interpretation and limits", "",
              "Compare the primary metric nDCG@10 and tradeoffs in recall, MRR and latency; higher cosine scores do not prove relevance. The discussed vaccine and violence queries plus post-hoc extreme cases illustrate behavior, not a representative sample.", "",
              "These are reused, previously inspected queries. Intervals use 5000 paired query-bootstrap draws (seed 20261116), are exploratory and unadjusted for repeated experiments. All 50 queries form one shared-paper connected group, so a meaningful cluster bootstrap is unavailable. Gains need independent confirmation. Two changes were combined; their individual effects were not isolated. Unjudged papers are not known irrelevant.", "",
              "All three methods ran on the same loaded index with rotating order. Latency includes retrieval and query expansion but excludes loading, assessment and file writes. Original models, saved runs and UI/defaults remain unchanged. `model_spec.json` plus `stop_words.json` reproduce this variant without duplicating the index.", "",
              "Reproduce a search: `SciFact/.venv/bin/python TREC-COVID/rocchio_filtered.py --query \"What vaccine candidates are being tested for Covid-19?\" --top-k 10`.", ""]
    (OUT/"REPORT.md").write_text('\n'.join(lines))
    write_json(OUT/"verification.json", {k:v for k,v in result.items() if k not in ["models","comparisons"]})
    write_json(OUT/"artifact_manifest.json", {str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()})
    print(json.dumps(result,indent=2),flush=True)


if __name__ == "__main__":
    main()
