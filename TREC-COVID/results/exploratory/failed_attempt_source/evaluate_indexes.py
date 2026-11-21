"""Frozen two-model evaluation, followed separately by declared exploratory runs."""
import argparse
import gc
import json
import math
import os
import resource
import subprocess
import sys
import threading
from importlib.metadata import version
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np

from evaluation_support import ROOT, LABELS, clusters, library_metrics, paired, read_inputs, sha, write_json, write_tsv
from exploratory_models import BM25Ranker, LogOnly, StopwordFiltered


def peak():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def load_fixed(name):
    folder = ROOT / "data/index" / name
    config = json.loads((folder / "build_config.json").read_text())
    if sha(folder / "model.joblib") != config["artifact_sha256"]["model.joblib"]:
        raise ValueError("Frozen model hash mismatch")
    model = joblib.load(folder / "model.joblib")
    model.validate()
    return model


def worker(name, phase):
    started = perf_counter()
    queries, judgments, skipped = read_inputs()
    output = ROOT / "results" / phase / name
    output.mkdir()
    step = ["loading/building model"]
    stop = threading.Event()
    def monitor():
        while not stop.wait(10):
            print(f"PROGRESS {phase}/{name}: {step[0]}, {perf_counter()-started:.0f}s, peak RSS {peak()/2**20:.0f} MiB", flush=True)
            if peak() > 3 * 2**30:
                write_json(output / "resource_stop.json", dict(status="STOPPED", reason="Sampled 3 GiB memory guard", peak_RSS_bytes=peak()))
                os._exit(3)
    threading.Thread(target=monitor, daemon=True).start()
    tick = perf_counter()
    if phase == "evaluation":
        model = load_fixed(name)
        artifact = ROOT / "data/index" / name / "model.joblib"
        build_seconds = None
    else:
        if name == "stem_stopwords":
            model = StopwordFiltered(load_fixed("improved"))
        else:
            docs = [{k: r[k] for k in ("_id", "title", "text")} for r in
                    (json.loads(line) for line in (ROOT / "data/raw/corpus.jsonl").open())]
            model = LogOnly(docs) if name == "log_only" else BM25Ranker(docs)
            del docs
        build_seconds = perf_counter() - tick
        artifact = output / "model.joblib"
        joblib.dump(model, artifact)
    load_or_build_seconds = perf_counter() - tick
    ids = model.ids
    valid_ids = set(ids)
    if len(ids) != 171332 or len(valid_ids) != 171332 or any(set(docs) - valid_ids for docs in judgments.values()):
        raise ValueError("Full corpus or qrel paper references invalid")
    model.search("virus weather temperature", top_k=100)
    ranked, timings = {}, {}
    step[0] = "retrieving all 50 queries"
    for query in queries:
        qid = query["_id"]
        tick = perf_counter()
        rows = model.search(query["text"], top_k=100)
        timings[qid] = (perf_counter() - tick) * 1000
        if (len(rows) > 100 or len({r["document_id"] for r in rows}) != len(rows)
                or [r["rank"] for r in rows] != list(range(1, len(rows)+1))
                or any(r["document_id"] not in valid_ids or not math.isfinite(r["score"]) or r["score"] <= 0 for r in rows)
                or rows != sorted(rows, key=lambda r: (-r["score"], r["document_id"]))):
            raise ValueError("Invalid ranking")
        ranked[qid] = [(r["document_id"], r["score"]) for r in rows]
    write_tsv(output / "rankings.tsv", [dict(query_id=qid, document_id=doc, rank=i, score=format(score,'.17g'))
              for qid, docs in ranked.items() for i, (doc, score) in enumerate(docs,1)],
              fields=["query_id", "document_id", "rank", "score"])
    import csv
    saved = {q["_id"]: [] for q in queries}
    with (output / "rankings.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            saved[row["query_id"]].append((row["document_id"], float(row["score"])))
    if saved != ranked:
        raise ValueError("Stored TSV ranks/scores differ")
    step[0] = "reload reproducibility"
    del model
    gc.collect()
    model = joblib.load(artifact)
    for query in queries:
        rows = model.search(query["text"], top_k=100)
        old = ranked[query["_id"]]
        if ([r["document_id"] for r in rows] != [d for d,_ in old]
                or any(not math.isclose(r["score"], score, rel_tol=1e-12, abs_tol=1e-12) for r,(_,score) in zip(rows,old))):
            raise ValueError("Reload changed final ranks/scores")
    matrix = getattr(model, "matrix", None)
    array_bytes = matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes if matrix is not None else None
    step[0] = "evaluating saved ranks"
    tick = perf_counter()
    scores, means = library_metrics(judgments, {qid:[doc for doc,_ in rows] for qid,rows in saved.items()})
    evaluation_seconds = perf_counter() - tick
    per_query = []
    for query in queries:
        qid = query["_id"]
        docs = [d for d,_ in ranked[qid]]
        relevant = {d for d,g in judgments[qid].items() if g >= 1}
        first = next((i for i,d in enumerate(docs,1) if d in relevant),None)
        per_query.append(dict(query_id=qid, query=query["text"], **scores[qid], relevant_papers=len(relevant),
                              relevant_found_top10=len(relevant & set(docs[:10])), relevant_found_top100=len(relevant & set(docs)),
                              first_relevant_rank=first, fully_relevant_top10=sum(judgments[qid].get(d,0)==2 for d in docs[:10]),
                              unjudged_top10=sum(d not in judgments[qid] for d in docs[:10]), returned=len(docs), latency_ms=timings[qid],
                              recall_at_100_ceiling=min(100,len(relevant))/len(relevant)))
    write_tsv(output / "per_query.tsv", per_query)
    summary = dict(name=name, phase=phase, metrics={label:means[key] for label,key in LABELS.items()},
                   queries=50, corpus_documents=len(ids), ranking_rows=sum(map(len,ranked.values())),
                   latency_ms=dict(mean=float(np.mean(list(timings.values()))),median=float(np.median(list(timings.values()))),p95=float(np.quantile(list(timings.values()),.95))),
                   queries_relevant_at_rank1=sum(r["first_relevant_rank"]==1 for r in per_query),
                   queries_without_relevant_top10=sum(r["relevant_found_top10"]==0 for r in per_query),
                   queries_without_relevant_top100=sum(r["relevant_found_top100"]==0 for r in per_query),
                   queries_returning_under_100=sum(r["returned"]<100 for r in per_query),
                   build_or_derive_seconds=build_seconds, load_or_build_and_save_seconds=load_or_build_seconds,
                   evaluation_seconds=evaluation_seconds, total_worker_seconds=perf_counter()-started,
                   peak_RSS_bytes=peak(), sparse_array_bytes=array_bytes, serialized_model_bytes=artifact.stat().st_size,
                   matrix_shape=list(matrix.shape) if matrix is not None else None,
                   matrix_nnz=int(matrix.nnz) if matrix is not None else None,
                   bm25_settings=dict(k1=1.5,b=.75,epsilon=.25,average_document_length=model.bm25.avgdl) if name=="bm25" else None,
                   removed_stems=model.removed_stems if name=="stem_stopwords" else None,
                   versions={p:version(p) for p in ("numpy","scipy","scikit-learn","rank-bm25","snowballstemmer","ir-measures","pytrec-eval-terrier")},
                   model_sha256=sha(artifact), ignored_unjudged_sentinel_rows=skipped,
                   all_50_rankings_reproduced_after_reload=True, library_direct_arithmetic_agreement=True,
                   score_kind="BM25 ranking score" if name=="bm25" else "L2 TF-IDF cosine",
                   timing="One identical nonfinal warmup; one measured retrieval per query, including transform/scoring/top-100/record assembly; excludes load/build/save, evaluation and reproducibility replay. Sequential one-model-at-a-time runs; machine/order effects possible.",
                   exploratory=phase=="exploratory", completed_at_utc=datetime.now(timezone.utc).isoformat())
    if peak() > 3*2**30:
        raise MemoryError("Memory guard exceeded")
    summary["output_sha256"] = {p.name:sha(p) for p in output.iterdir() if p.is_file()}
    write_json(output / "summary.json", summary)
    stop.set()
    print(json.dumps(dict(name=name,metrics=summary["metrics"],mean_latency_ms=summary["latency_ms"]["mean"],peak_MiB=peak()/2**20)),flush=True)


def run(phase):
    folder = ROOT / "results" / phase
    if folder.exists():
        raise FileExistsError("Refusing to overwrite recorded evaluation")
    queries, judgments, skipped = read_inputs()
    if phase=="exploratory" and not (ROOT / "results/evaluation/comparison.json").exists():
        raise ValueError("Finish/freeze the fixed comparison first")
    names = ["baseline","improved"] if phase=="evaluation" else [c["name"] for c in json.loads((ROOT/"exploratory_plan.json").read_text())["variants"]]
    source_plan=json.loads((ROOT/"results/full_index_build/plan.json").read_text())
    protected=dict(source_plan["protected_sha256"])
    for name in ("baseline","improved"):
        for p in (ROOT/"data/index"/name).iterdir():
            if p.is_file():protected[str(p.relative_to(ROOT.parent))]=sha(p)
    if any(sha(ROOT.parent/p)!=h for p,h in protected.items()):raise ValueError("Protected artifact mismatch")
    folder.mkdir()
    protocol=dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),phase=phase,models=names,
                  source_plan_sha256=sha(ROOT/"plan.json"),exploratory_plan_sha256=sha(ROOT/"exploratory_plan.json"),
                  query_ids=[q["_id"] for q in queries],query_text_field="text only; metadata not concatenated",
                  relevance="grade >=1 for recall/MRR; raw -1 records omitted as unjudged, not converted to judged 0",
                  ndcg="Linear supplied gain; log2(rank+1) discount; all supplied grades for ideal, cut at 10",
                  recall="Uncapped relevant-found-in-top-100 / all supplied relevant papers",
                  unjudged="Keep rank position, zero relevance credit; absent label is not confirmed irrelevance",
                  aggregation="Macro mean over all 50 queries including zeros",primary_metric="nDCG@10",
                  providers="ir-measures pytrec_eval nDCG/Recall and msmarco RR; saved ranks preserved with unique evaluator order scores; every value/mean checked against direct arithmetic",
                  uncertainty="Paired query percentile bootstrap, 5000 draws, seed 20261116; shared-paper cluster sensitivity only if >=2 groups; exploratory comparisons unadjusted for selection/multiplicity",
                  protected_sha256=protected,
                  code_sha256={p.name:sha(p) for p in (Path(__file__),ROOT/"evaluation_support.py",ROOT/"exploratory_models.py",ROOT/"tfidf_pipeline.py")})
    write_json(folder/"protocol.json",protocol)
    write_json(folder/"queries.json",queries)
    all_summaries={}
    for name in names:
        print(f"START {phase}/{name}",flush=True)
        result=subprocess.run([sys.executable,str(Path(__file__)),"--phase",phase,"--worker",name])
        if result.returncode:
            write_json(folder/(name+"_failure.json"),dict(name=name,returncode=result.returncode,status="FAILED; no silent corpus/parameter change"))
            if phase=="evaluation":raise RuntimeError("Fixed evaluation failed")
        else:all_summaries[name]=json.loads((folder/name/"summary.json").read_text())
    import csv
    def metrics(path):
        with path.open() as f:return {r["query_id"]:r for r in csv.DictReader(f,delimiter="\t")}
    reference="baseline" if phase=="evaluation" else "improved"
    ref=metrics(ROOT/"results/evaluation"/reference/"per_query.tsv")
    grouped=clusters(queries,judgments)
    comparisons={}
    for name in names:
        if name not in all_summaries or (phase=="evaluation" and name==reference):continue
        candidate=metrics(folder/name/"per_query.tsv")
        comparisons[name]={label:paired([float(candidate[q["_id"]][key])-float(ref[q["_id"]][key]) for q in queries],grouped) for label,key in LABELS.items()}
        write_tsv(folder/(name+"_paired_differences.tsv"),[dict(query_id=q["_id"],**{label:float(candidate[q["_id"]][key])-float(ref[q["_id"]][key]) for label,key in LABELS.items()}) for q in queries])
    if any(sha(ROOT.parent/p)!=h for p,h in protected.items()):raise ValueError("Protected artifact changed")
    report=dict(status="COMPLETE" if len(all_summaries)==len(names) else "COMPLETE WITH RECORDED EXPERIMENT FAILURES",
                phase=phase,models=all_summaries,reference=reference,comparisons=comparisons,shared_paper_clusters=len(grouped),
                cluster_sizes=list(map(len,grouped)),protected_files_unchanged=len(protected),
                inference="Fixed transfer comparison" if phase=="evaluation" else "Exploratory: reused test queries; no independent final confirmation or adjusted winner inference")
    write_json(folder/"comparison.json",report)
    print(json.dumps(dict(status=report["status"],clusters=len(grouped),comparisons=comparisons),indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=["evaluation","exploratory"],required=True)
    parser.add_argument("--worker")
    args=parser.parse_args()
    worker(args.worker,args.phase) if args.worker else run(args.phase)
