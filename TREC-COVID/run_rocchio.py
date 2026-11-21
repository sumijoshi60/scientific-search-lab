"""One declared Rocchio PRF experiment. Preserve all earlier models and runs."""

import csv
import gc
import hashlib
import json
import math
import os
import resource
import sys
import threading
from datetime import datetime, timezone
from importlib.metadata import version
from time import perf_counter

import joblib
import numpy as np

from evaluation_support import ROOT, LABELS, clusters, library_metrics, paired, read_inputs, sha, write_json, write_tsv
from build_full_indexes import matrix_hash
from rocchio import RocchioRanker, load_rocchio


OUT = ROOT / "results/rocchio"
PARAMETERS = dict(feedback_documents=5, expansion_terms=20, alpha=1.0, beta=0.5)


def peak():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def read_saved(folder):
    result = {}
    with (folder / "rankings.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            result.setdefault(row["query_id"], []).append((row["document_id"], float(row["score"])))
    return result


def validate(rows, ids):
    if (len(rows) > 100 or len({r["document_id"] for r in rows}) != len(rows)
            or [r["rank"] for r in rows] != list(range(1, len(rows)+1))
            or any(r["document_id"] not in ids or not math.isfinite(r["score"]) or not 0 < r["score"] <= 1+1e-12 for r in rows)
            or rows != sorted(rows, key=lambda r: (-r["score"], r["document_id"]))):
        raise ValueError("Invalid ranking")


def main():
    if OUT.exists():
        raise FileExistsError("Rocchio experiment already exists; refusing to overwrite")
    started = perf_counter()
    prior = json.loads((ROOT / "results/exploratory/protocol.json").read_text())
    protected = dict(prior["protected_sha256"])
    for phase, names in [("evaluation", ["baseline", "improved"]),
                         ("exploratory", ["bm25", "log_only", "stem_stopwords"])]:
        for name in names:
            folder = ROOT / "results" / phase / name
            for file in ("rankings.tsv", "per_query.tsv", "summary.json"):
                protected[str((folder/file).relative_to(ROOT.parent))] = sha(folder/file)
    bm25_folder = ROOT / "results/exploratory/bm25"
    bm25_summary = json.loads((bm25_folder/"summary.json").read_text())
    if sha(bm25_folder/"model.joblib") != bm25_summary["model_sha256"]:
        raise ValueError("BM25 comparison model changed")
    protected[str((bm25_folder/"model.joblib").relative_to(ROOT.parent))] = bm25_summary["model_sha256"]
    if any(sha(ROOT.parent/name) != expected for name, expected in protected.items()):
        raise ValueError("Protected artifacts differ before experiment")
    manifest = json.loads((ROOT / "results/download_manifest.json").read_text())
    for record in manifest["archive_members"]:
        if sha(ROOT / record["local_path"]) != record["sha256"]:
            raise ValueError("Raw dataset changed")
    baseline_folder = ROOT / "data/index/baseline"
    baseline_config = json.loads((baseline_folder/"build_config.json").read_text())
    baseline_path = baseline_folder/"model.joblib"
    if sha(baseline_path) != baseline_config["artifact_sha256"]["model.joblib"]:
        raise ValueError("Original TF-IDF model changed")
    sources = [ROOT/"rocchio.py", ROOT/"tfidf_pipeline.py", ROOT.parent/"SciFact/build_tfidf.py", ROOT.parent/"SciFact/experiment_models.py"]
    spec = dict(kind="positive_only_rocchio_prf", parameters=PARAMETERS,
                base_model=str(baseline_path.relative_to(ROOT)), base_model_sha256=sha(baseline_path),
                corpus_sha256=baseline_config["source_sha256"],
                source_sha256={str(p.relative_to(ROOT.parent)):sha(p) for p in sources})
    protocol = dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),
                    authorization="User requested separate Rocchio on original TF-IDF, comparison and explanation",
                    status="Exploratory extension after earlier scores; not an independent final test",
                    settings=PARAMETERS,gamma=0,
                    feedback_selection="Top 5 positive original TF-IDF results; exact ties by ID string. No qrels or manual relevance input.",
                    expansion_selection="Top 20 positive centroid features absent from original query; descending mean TF-IDF, exact ties by feature string. No additional stopword/frequency filter.",
                    update="Retain all original features; add beta times centroid weights for original features plus selected new features; L2 normalize. No corpus refit.",
                    fallback="Unknown/blank query yields no results; no positive feedback or beta=0 uses original normalized query",
                    primary_metric="nDCG@10",other_metrics=["Recall@100","MRR@10","latency"],
                    assessment="Same linear graded nDCG/log2 discount, grade >=1 recall/MRR, raw -1 omitted as unjudged; macro all 50 queries",
                    latency="Alternate method order by query. Same one-time synthetic warmup. Fresh baseline and total Rocchio retrieval measured on the same loaded model; Rocchio includes first-pass selection, feedback/term construction, normalization, second scoring and result assembly. Trace bookkeeping is included. Excludes model loading, evaluation, saving and replay.",
                    bm25_comparison="Reuse unchanged BM25 quality scores/rankings. Its historical latency is contextual, not a controlled same-session speed comparison.",
                    uncertainty="5000 paired query-bootstrap draws, seed 20261116; shared-paper sensitivity only with >=2 groups. Exploratory, unadjusted for selection/multiplicity; no significance guarantee.",
                    protected_sha256=protected,model_spec=spec,
                    code_sha256={p.name:sha(p) for p in [ROOT/"run_rocchio.py",ROOT/"rocchio.py",ROOT/"test_rocchio.py",ROOT/"evaluation_support.py"]},
                    versions={n:version(n) for n in ["numpy","scipy","scikit-learn","joblib","ir-measures","pytrec-eval-terrier"]})
    OUT.mkdir()
    write_json(OUT/"protocol.json",protocol)
    write_json(OUT/"model_spec.json",spec)
    # During retrieval read query text only, not qrels. Assessment happens afterward.
    queries = [json.loads(line) for line in (ROOT/"data/raw/queries.jsonl").read_text().splitlines()]
    queries.sort(key=lambda q:int(q["_id"]))
    if len(queries) != 50 or len({q["_id"] for q in queries}) != 50:
        raise ValueError("Full unique query group required")
    write_json(OUT/"queries.json",queries)
    stage = ["loading verified original model"]
    stop = threading.Event()
    def monitor():
        while not stop.wait(10):
            print(f"PROGRESS Rocchio: {stage[0]}, {perf_counter()-started:.0f}s, peak RSS {peak()/2**20:.0f} MiB",flush=True)
            if peak() > 3*2**30:
                write_json(OUT/"resource_stop.json",dict(peak_RSS_bytes=peak(),status="STOPPED at sampled 3 GiB guard"))
                os._exit(3)
    threading.Thread(target=monitor,daemon=True).start()
    ranker = load_rocchio()
    original = ranker.base
    valid_ids = set(original.ids)
    if len(valid_ids) != 171332 or matrix_hash(original.matrix) != baseline_config["matrix_sha256"]:
        raise ValueError("Full original matrix mismatch")
    reference = read_saved(ROOT/"results/evaluation/baseline")
    runs = {"baseline_control":{},"rocchio":{}}
    timing = {name:{} for name in runs}
    traces = {}
    original.search("virus weather temperature",100)
    ranker.search_with_trace("virus weather temperature",100)
    stage[0] = "paired full-corpus retrieval; qrels not loaded"
    for i,query in enumerate(queries):
        qid = query["_id"]
        for name in (["baseline_control","rocchio"] if i%2==0 else ["rocchio","baseline_control"]):
            tick = perf_counter()
            if name == "rocchio":
                rows,trace = ranker.search_with_trace(query["text"],100)
                elapsed = (perf_counter()-tick)*1000
                traces[qid] = trace
            else:
                rows = original.search(query["text"],100)
                elapsed = (perf_counter()-tick)*1000
            validate(rows,valid_ids)
            runs[name][qid] = [(r["document_id"],r["score"]) for r in rows]
            timing[name][qid] = elapsed
        if ([d for d,_ in runs["baseline_control"][qid]] != [d for d,_ in reference[qid]]
                or any(not math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12) for (_,a),(_,b) in zip(runs["baseline_control"][qid],reference[qid]))):
            raise ValueError("Fresh baseline differs from historical original")
        if [d["document_id"] for d in traces[qid]["feedback_documents"]] != [d for d,_ in reference[qid][:5]]:
            raise ValueError("Feedback did not come from the original top 5")
    if matrix_hash(original.matrix) != baseline_config["matrix_sha256"]:
        raise ValueError("Rocchio mutated original document matrix")
    for name in runs:
        folder=OUT/name;folder.mkdir()
        write_tsv(folder/"rankings.tsv",[dict(query_id=q["_id"],document_id=doc,rank=i,score=format(score,'.17g'))
                    for q in queries for i,(doc,score) in enumerate(runs[name][q["_id"]],1)],fields=["query_id","document_id","rank","score"])
        if read_saved(folder) != runs[name]:raise ValueError("Saved ranks/scores changed on TSV round-trip")
    (OUT/"feedback_traces.jsonl").write_text("".join(json.dumps(dict(query_id=q["_id"],**traces[q["_id"]]),ensure_ascii=False)+"\n" for q in queries))
    stage[0]="reload/reproduce all 50 query expansions and rankings"
    del ranker,original
    gc.collect()
    restored=load_rocchio()
    for query in queries:
        qid=query["_id"]
        rows,trace=restored.search_with_trace(query["text"],100)
        if ([r["document_id"] for r in rows] != [d for d,_ in runs["rocchio"][qid]]
                or any(not math.isclose(r["score"],score,rel_tol=1e-12,abs_tol=1e-12) for r,(_,score) in zip(rows,runs["rocchio"][qid]))
                or trace["added_terms"]!=traces[qid]["added_terms"]
                or trace["feedback_documents"]!=traces[qid]["feedback_documents"]):
            raise ValueError("Reload changed feedback, terms or results")
    if matrix_hash(restored.base.matrix)!=baseline_config["matrix_sha256"]:
        raise ValueError("Replayed document matrix changed")
    del restored
    gc.collect()
    stage[0]="evaluating stored ranks with supplied judgments"
    assessed_queries,judgments,skipped=read_inputs()
    if assessed_queries!=queries or any(set(docs)-valid_ids for docs in judgments.values()):
        raise ValueError("Assessment query/paper mismatch")
    groups=clusters(queries,judgments)
    all_scores,summaries={},{}
    eval_tick=perf_counter()
    for name in runs:
        ordered={qid:[doc for doc,_ in ranking] for qid,ranking in runs[name].items()}
        scores,means=library_metrics(judgments,ordered)
        all_scores[name]=scores
        rows=[]
        for q in queries:
            qid=q["_id"];docs=ordered[qid];relevant={d for d,g in judgments[qid].items() if g>=1}
            first=next((i for i,d in enumerate(docs,1) if d in relevant),None)
            rows.append(dict(query_id=qid,query=q["text"],**scores[qid],latency_ms=timing[name][qid],
                             first_relevant_rank=first,relevant_papers=len(relevant),relevant_found_top10=len(set(docs[:10])&relevant),
                             relevant_found_top100=len(set(docs)&relevant),unjudged_top10=sum(d not in judgments[qid] for d in docs[:10]),
                             returned=len(docs),added_terms=len(traces[qid]["added_terms"]) if name=="rocchio" else 0))
        write_tsv(OUT/name/"per_query.tsv",rows)
        times=list(timing[name].values())
        summary=dict(metrics={label:means[key] for label,key in LABELS.items()},queries=50,documents=171332,
                     ranking_rows=sum(map(len,runs[name].values())),latency_ms=dict(mean=float(np.mean(times)),median=float(np.median(times)),p95=float(np.quantile(times,.95))),
                     relevant_first=sum(r["first_relevant_rank"]==1 for r in rows),no_relevant_top10=sum(r["relevant_found_top10"]==0 for r in rows),
                     no_relevant_top100=sum(r["relevant_found_top100"]==0 for r in rows),
                     historical_baseline_reproduced=True if name=="baseline_control" else None,
                     all_feedback_and_rankings_reproduced_after_reload=True if name=="rocchio" else None,
                     library_direct_arithmetic_agreement=True)
        write_json(OUT/name/"summary.json",summary);summaries[name]=summary
    for q in queries:
        qid=q["_id"]
        old=all_scores["baseline_control"][qid]
        # Numeric baseline control agrees with previously evaluated fixed scores.
        with (ROOT/"results/evaluation/baseline/per_query.tsv").open() as f:
            saved=next(r for r in csv.DictReader(f,delimiter="\t") if r["query_id"]==qid)
        if any(not math.isclose(old[key],float(saved[key]),rel_tol=1e-12,abs_tol=1e-12) for key in LABELS.values()):
            raise ValueError("Historical baseline metric changed")
    with (bm25_folder/"per_query.tsv").open() as f:bm25_metrics={r["query_id"]:r for r in csv.DictReader(f,delimiter="\t")}
    comparisons={}
    for ref in ("baseline_control","bm25"):
        comparisons[ref]={label:paired([all_scores["rocchio"][q["_id"]][key] -
                (all_scores[ref][q["_id"]][key] if ref=="baseline_control" else float(bm25_metrics[q["_id"]][key])) for q in queries],groups)
                for label,key in LABELS.items()}
        write_tsv(OUT/("paired_vs_"+ref+".tsv"),[dict(query_id=q["_id"],**{label:all_scores["rocchio"][q["_id"]][key] -
              (all_scores[ref][q["_id"]][key] if ref=="baseline_control" else float(bm25_metrics[q["_id"]][key])) for label,key in LABELS.items()}) for q in queries])
    if any(sha(ROOT.parent/name)!=h for name,h in protected.items()):raise ValueError("Protected artifact changed")
    if any(sha(ROOT/name)!=h for name,h in protocol["code_sha256"].items()):raise ValueError("Experiment source changed during run")
    result=dict(status="COMPLETE",models=summaries,bm25_historical=bm25_summary,comparisons=comparisons,
                feedback_mean_added_terms=float(np.mean([len(t["added_terms"]) for t in traces.values()])),
                mean_stage_ms={key:float(np.mean([t[key]*1000 for t in traces.values()])) for key in ["first_pass_seconds","feedback_seconds","second_pass_seconds"]},
                shared_paper_clusters=len(groups),ignored_unjudged_sentinel_rows=skipped,
                total_seconds=perf_counter()-started,evaluation_and_comparison_seconds=perf_counter()-eval_tick,
                peak_RSS_bytes=peak(),protected_files_unchanged=len(protected),
                original_matrix_unchanged_in_memory_and_on_disk=True,
                exploratory=True,no_parameter_sweep=True,no_qrels_loaded_until_after_retrieval=True,
                completed_at_utc=datetime.now(timezone.utc).isoformat())
    write_json(OUT/"comparison.json",result)
    stop.set()
    print(json.dumps(dict(status=result["status"],models=summaries,comparisons=comparisons,mean_stage_ms=result["mean_stage_ms"],peak_RSS_MiB=peak()/2**20),indent=2),flush=True)


if __name__=="__main__":main()
