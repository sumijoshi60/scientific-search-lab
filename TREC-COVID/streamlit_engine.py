"""Single-model, verified loader for the local TREC-COVID interface."""

import gc
import hashlib
import json
import threading
from pathlib import Path
from time import perf_counter

import joblib

import tfidf_pipeline  # Make saved pipeline classes and shared source available.
import exploratory_models
from rocchio import RocchioRanker, load_rocchio
from rocchio_filtered import load_filtered
from bm25_feedback_ui import load_feedback_transform, make_feedback
from bm25_rocchio import weighted_search
from semantic_core import CONFIG as SEMANTIC_CONFIG, rrf
from semantic_streamlit import semantic_signature, semantic_candidates
from tinybert_streamlit import tinybert_signature, rerank_candidates


ROOT = Path(__file__).resolve().parent
LABELS = {
    "Original TF-IDF": "baseline",
    "Original TF-IDF + Rocchio — exploratory": "rocchio",
    "Filtered Rocchio — compare all three": "rocchio_filtered",
    "BM25 — exploratory": "bm25",
    "BM25 + Rocchio-style feedback — compare BM25": "bm25_rocchio",
    "Semantic search — exploratory": "semantic",
    "Hybrid retrieval — compare all four": "hybrid",
    "Hybrid + TinyBERT — compare all four": "tinybert",
    "Log TF + stemming (selected on SciFact)": "improved",
    "Log TF + stemming + stop-word filtering — exploratory": "stem_stopwords",
    "Log TF only — exploratory": "log_only",
}
EXPLORATORY = {"bm25", "stem_stopwords", "log_only", "rocchio", "rocchio_filtered", "bm25_rocchio", "semantic", "hybrid", "tinybert"}
ROCCHIO_MODELS = {"rocchio", "rocchio_filtered"}


def sha(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


class SingleModelSearch:
    def __init__(self):
        self.model = None
        self.loaded_name = None
        self.fingerprint = None
        self.lock = threading.RLock()
        self.semantic_cache_key = None
        self.semantic_cache = None
        self.tinybert_cache_key = None
        self.tinybert_cache = None

    def _load(self, name):
        if name not in set(LABELS.values()):
            raise ValueError("Unknown search version")
        if name in ROCCHIO_MODELS:
            record = ROOT / "results" / name / "model_spec.json"
            config = json.loads(record.read_text())
            folder = (ROOT / config["base_model"]).parent
            expected = config["base_model_sha256"]
        elif name in ("baseline", "improved"):
            folder = ROOT / "data/index" / name
            record = folder / "build_config.json"
            config = json.loads(record.read_text())
            expected = config["artifact_sha256"]["model.joblib"]
        else:
            folder = ROOT / "results/exploratory" / name
            record = folder / "summary.json"
            config = json.loads(record.read_text())
            expected = config["model_sha256"]
        path = folder / "model.joblib"
        corpus = ROOT / "data/raw/corpus.jsonl"
        fingerprint = (name, sha(record), path.stat().st_size, path.stat().st_mtime_ns,
                       corpus.stat().st_size, corpus.stat().st_mtime_ns)
        if self.model is not None and fingerprint == self.fingerprint:
            return
        # Release the previous model before deserializing the next large object.
        self.model = None
        self.loaded_name = self.fingerprint = None
        gc.collect()
        if sha(path) != expected:
            raise ValueError("Saved model checksum mismatch. Restore the evaluated model.")
        manifest = json.loads((ROOT / "results/download_manifest.json").read_text())
        corpus_hash = next(r["sha256"] for r in manifest["archive_members"]
                           if r["local_path"] == "data/raw/corpus.jsonl")
        if sha(corpus) != corpus_hash:
            raise ValueError("Corpus differs from the evaluated dataset.")
        if name == "rocchio_filtered":
            model = load_filtered(record)
        elif name == "rocchio":
            model = load_rocchio(record)
        else:
            model = joblib.load(path)
        papers = model.base if name in ROCCHIO_MODELS else model
        if (len(papers.ids) != 171332 or len(set(papers.ids)) != 171332
                or papers.ids != [d["_id"] for d in papers.documents]):
            raise ValueError("Saved model IDs and paper records are misaligned.")
        if name in ROCCHIO_MODELS:
            pass  # Both Rocchio loaders validate their base and frozen sources.
        elif hasattr(model, "validate"):
            model.validate()
        elif model.bm25.corpus_size != 171332:
            raise ValueError("BM25 corpus count differs from the full dataset.")
        self.model, self.loaded_name, self.fingerprint = model, name, fingerprint

    def search(self, name, query, top_k):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Enter a scientific query.")
        if top_k not in (5, 10, 20):
            raise ValueError("Choose 5, 10 or 20 results.")
        with self.lock:
            if name == "tinybert":
                return self._search_tinybert(query.strip(), top_k)
            if name in ("semantic", "hybrid"):
                return self._search_semantic(query.strip(), top_k, name)
            if name == "bm25_rocchio":
                return self._search_bm25_feedback(query.strip(), top_k)
            self._load(name)
            started = perf_counter()
            if name in ROCCHIO_MODELS:
                results, trace = self.model.search_with_trace(query.strip(), top_k=top_k)
            else:
                results = self.model.search(query.strip(), top_k=top_k)
            elapsed = perf_counter() - started
            response = dict(query=query.strip(), model=name, results=results,
                            latency_seconds=elapsed, experimental=name in EXPLORATORY,
                            score_label="BM25 score" if name == "bm25" else "Cosine similarity")
            if name in ROCCHIO_MODELS:
                # Same base object, no second loaded index; comparison time is separate.
                tick = perf_counter()
                response["original_results"] = self.model.base.search(query.strip(), top_k=top_k)
                response["original_latency_seconds"] = perf_counter() - tick
                response["rocchio_trace"] = trace
                response["feedback_papers"] = [dict(document_id=d["document_id"],
                    title=self.model.base.documents[self.model.base.ids.index(d["document_id"])]["title"],
                    first_pass_cosine=d["first_pass_cosine"]) for d in trace["feedback_documents"]]
                if name == "rocchio_filtered":
                    # Share the verified baseline matrix; no second full index.
                    spec = json.loads((ROOT / "results/rocchio/model_spec.json").read_text())
                    comparison = RocchioRanker(self.model.base, **spec["parameters"])
                    tick = perf_counter()
                    rows, old_trace = comparison.search_with_trace(query.strip(), top_k=top_k)
                    response["comparison_rocchio_latency_seconds"] = perf_counter() - tick
                    response["comparison_rocchio_results"] = rows
                    response["comparison_rocchio_trace"] = old_trace
            return response

    def _search_bm25_feedback(self, query, top_k, candidate_depth=None):
        # The lock covers loading, feedback and both passes. Only one large index.
        self._load("bm25")
        vectorizer, stop_words, spec = load_feedback_transform()
        expected = spec["models"]["bm25"]
        saved = json.loads((ROOT / "results/exploratory/bm25/summary.json").read_text())
        if saved["model_sha256"] != expected["sha256"]:
            raise ValueError("BM25 differs from the evaluated feedback model")
        started = perf_counter()
        original = self.model.search(query, top_k=max(top_k, spec["parameters"]["feedback_documents"], candidate_depth or 0))
        first_elapsed = perf_counter() - started
        feedback = original[:spec["parameters"]["feedback_documents"]]
        tick = perf_counter()
        documents = [self.model.documents[self.model.ids.index(d["document_id"])] for d in feedback]
        trace = make_feedback(vectorizer, documents, query, stop_words, spec["parameters"])
        feedback_elapsed = perf_counter() - tick
        tick = perf_counter()
        expanded = weighted_search(self.model, query, trace, top_k=top_k)
        second_elapsed = perf_counter() - tick
        response = dict(query=query, model="bm25_rocchio", results=expanded,
                    original_results=original[:top_k], original_latency_seconds=first_elapsed,
                    latency_seconds=perf_counter()-started,
                    feedback_latency_seconds=feedback_elapsed, second_pass_latency_seconds=second_elapsed,
                    experimental=True, score_label="BM25 score", feedback_trace=trace,
                    feedback_papers=[dict(document_id=d["document_id"], title=d["title"],
                                          first_pass_bm25_score=d["score"]) for d in feedback])
        if candidate_depth is not None:
            response["bm25_candidates"] = original
        return response

    def _get_semantic(self, query):
        key = (query, semantic_signature())
        if key != self.semantic_cache_key:
            # Release the current large index before the separate semantic worker.
            self.model = None
            self.loaded_name = self.fingerprint = None
            self.semantic_cache_key = self.semantic_cache = None
            gc.collect()
            data = semantic_candidates(query)
            self.semantic_cache, self.semantic_cache_key = data, key
        return self.semantic_cache

    def _search_semantic(self, query, top_k, name):
        dense = self._get_semantic(query)
        dense_rows = dense["rankings"]
        if name == "semantic":
            wanted = {d for d,_ in dense_rows[:top_k]}
            papers = {}
            with (ROOT/"data/raw/corpus.jsonl").open() as stream:
                for line in stream:
                    paper = json.loads(line)
                    if paper["_id"] in wanted:
                        papers[paper["_id"]] = paper
            return dict(query=query, model=name, results=self._assemble(dense_rows[:top_k],papers),
                        latency_seconds=dense["latency_ms"]/1000, experimental=True,
                        score_label="Cosine similarity")
        control = self._search_bm25_feedback(query, top_k, candidate_depth=SEMANTIC_CONFIG["candidate_depth"])
        tick = perf_counter()
        lexical = control["bm25_candidates"]
        fused = rrf([[d["document_id"] for d in lexical],[d for d,_ in dense_rows]],
                    k=SEMANTIC_CONFIG["rrf_k"],top_k=top_k)
        fusion_elapsed = perf_counter()-tick
        wanted = {d for d,_ in fused} | {d for d,_ in dense_rows[:top_k]}
        papers = {d["_id"]:d for d in self.model.documents if d["_id"] in wanted}
        semantic_results = self._assemble(dense_rows[:top_k],papers)
        hybrid_results = self._assemble(fused,papers)
        hybrid_time = dense["latency_ms"]/1000 + control["original_latency_seconds"] + fusion_elapsed
        comparisons = {
            "bm25": dict(results=control["original_results"],latency_seconds=control["original_latency_seconds"],score_label="BM25 score"),
            "bm25_rocchio": dict(results=control["results"],latency_seconds=control["latency_seconds"],score_label="BM25 score"),
            "semantic": dict(results=semantic_results,latency_seconds=dense["latency_ms"]/1000,score_label="Cosine similarity"),
            "hybrid": dict(results=hybrid_results,latency_seconds=hybrid_time,score_label="RRF score"),
        }
        lexical_rank = {d["document_id"]:i for i,d in enumerate(lexical,1)}
        semantic_rank = {d:i for i,(d,_) in enumerate(dense_rows,1)}
        trace = [dict(document_id=d, bm25_rank=lexical_rank.get(d),semantic_rank=semantic_rank.get(d),rrf_score=s)
                 for d,s in fused]
        return dict(query=query,model=name,results=hybrid_results,latency_seconds=hybrid_time,
                    experimental=True,score_label="RRF score",comparisons=comparisons,
                    fusion_trace=trace,feedback_trace=control["feedback_trace"],feedback_papers=control["feedback_papers"],
                    candidate_counts=dict(bm25=len(lexical),semantic=len(dense_rows)))

    @staticmethod
    def _assemble(rows, papers):
        return [dict(rank=i,document_id=d,score=s,title=papers[d].get("title") or "",text=papers[d].get("text") or "")
                for i,(d,s) in enumerate(rows,1)]

    def _search_tinybert(self, query, top_k):
        bm25_path=ROOT/'results/exploratory/bm25/model.joblib'
        key=(query,semantic_signature(),tinybert_signature(),
             sha(ROOT/'results/exploratory/bm25/summary.json'),
             bm25_path.stat().st_size,bm25_path.stat().st_mtime_ns,
             sha(ROOT/'results/bm25_rocchio/model_spec.json'),
             sha(ROOT/'results/interface_bm25_rocchio_assets/manifest.json'))
        cached=key==self.tinybert_cache_key
        if not cached:
            self.tinybert_cache_key=self.tinybert_cache=None
            # Always retrieve/rerank100, independently of displayed result count.
            base=self._search_semantic(query,100,'hybrid')
            self.model=None
            self.loaded_name=self.fingerprint=None
            gc.collect()
            neural=rerank_candidates(query,base['results'])
            rerank_time=neural['trace']['latency_ms']/1000
            total=base['latency_seconds']+rerank_time
            comparisons={n:base['comparisons'][n] for n in ['bm25','bm25_rocchio','hybrid']}
            comparisons['tinybert']=dict(results=neural['results'],latency_seconds=total,
                                         score_label='TinyBERT relevance logit')
            self.tinybert_cache=dict(query=query,model='tinybert',results=neural['results'],
                comparisons=comparisons,latency_seconds=total,rerank_latency_seconds=rerank_time,
                rerank_trace=neural['trace'],hybrid_candidate_count=len(base['results']),
                candidate_counts=base['candidate_counts'],experimental=True,score_label='TinyBERT relevance logit',
                feedback_trace=base['feedback_trace'],feedback_papers=base['feedback_papers'])
            self.tinybert_cache_key=key
        response=dict(self.tinybert_cache)
        response['results']=response['results'][:top_k]
        response['comparisons']={n:dict(d,results=d['results'][:top_k]) for n,d in response['comparisons'].items()}
        response['rank_movements']=[dict(document_id=d['document_id'],title=d['title'],hybrid_rank=d['hybrid_rank'],
            reranked_rank=d['rank'],change=d['hybrid_rank']-d['rank'],score=d['score'],
            paper_truncated=d['document_id'] in response['rerank_trace']['truncated_ids']) for d in self.tinybert_cache['results']]
        response['cached_measurements']=cached
        return response
