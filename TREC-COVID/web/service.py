"""Presentation adapter for the existing, fixed TREC-COVID search engine.

Nothing in this module retrieves or reranks papers. The evaluated engine owns
model loading, corpus validation, caching, paid requests and all ranking policy.
"""
from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
import secrets
import sqlite3
import sys
import threading
from urllib.parse import quote, urlsplit

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

METHOD = "minilm_haiku_unique"
LABEL = "BM25 + MiniLM + Haiku — unique papers"
RESULT_LIMIT = 100
MAX_SESSIONS = 32
MAX_RESULT_BYTES = 2 * 1024 * 1024


class RequestError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def create_engine():
    from streamlit_dedup_engine import DedupCachedSearch, METHOD as current
    if current != METHOD:
        raise RuntimeError("The fixed search method changed")
    return DedupCachedSearch()


def source_record(metadata):
    """Use dataset identifiers/URLs only; reject non-HTTP and unrelated URLs."""
    metadata = metadata if isinstance(metadata, dict) else {}
    pmid = str(metadata.get("pubmed_id") or "")
    if re.fullmatch(r"\d+", pmid):
        return "PubMed", f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
    doi = str(metadata.get("doi") or "").strip()
    if re.fullmatch(r"10\.\d{4,9}/\S+", doi):
        return "DOI", "https://doi.org/" + quote(doi, safe="/():;._-")
    urls = metadata.get("url") or []
    if isinstance(urls, str):
        urls = [urls]
    if not isinstance(urls, list):
        return "", ""
    for url in urls:
        if not isinstance(url, str):
            continue
        try:
            parsed = urlsplit(url)
            host = (parsed.hostname or "").lower()
            if parsed.scheme not in {"http", "https"} or parsed.username or parsed.password:
                continue
            if host in {"pubmed.ncbi.nlm.nih.gov", "www.ncbi.nlm.nih.gov", "pmc.ncbi.nlm.nih.gov"}:
                label = "PubMed Central" if "pmc" in url.lower() else "PubMed"
            elif host in {"medrxiv.org", "www.medrxiv.org"}:
                label = "medRxiv"
            elif host == "doi.org":
                label = "DOI"
            else:
                continue
            return label, "https://" + parsed.netloc + parsed.path + ("?" + parsed.query if parsed.query else "")
        except ValueError:
            continue
    return "", ""


def present_result(result, result_id):
    """Project records to UI fields, keeping original rank, ID, text and score."""
    papers = []
    for row in result["results"]:
        label, url = source_record(row.get("metadata"))
        papers.append(dict(id=row["document_id"], rank=row["rank"], title=row["title"],
                           text=row["text"], score=row.get("score"),
                           sourceLabel=label, sourceUrl=url))
    cache = result.get("result_cache", {})
    trace = result.get("haiku_trace", {})
    hit = bool(cache.get("hit"))
    return dict(result_id=result_id, query=result["query"], papers=papers,
                seconds=result["request_latency_seconds"], cached=hit,
                original_seconds=cache.get("original_request_seconds"),
                cost_usd="0" if hit else trace.get("estimated_cost_usd"),
                api_calls=0 if hit else trace.get("api_calls", 0),
                retried=False if hit else bool(trace.get("retried")),
                fallback=bool(trace.get("fallback")))


@dataclass
class Session:
    id: str
    csrf: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    result: dict | None = None
    public: dict | None = None
    context: str | None = None


class SearchService:
    def __init__(self, engine_factory=create_engine, feedback_store=None):
        if feedback_store is None:
            from feedback_store import FeedbackStore
            feedback_store = FeedbackStore()
        self.engine_factory = engine_factory
        self.feedback_store = feedback_store
        self.engine = None
        self.sessions = OrderedDict()
        self.lock = threading.RLock()
        self.gate = threading.Lock()
        self.phase = "starting"
        self.warm_thread = None

    def session(self, identity=None):
        with self.lock:
            item = self.sessions.get(identity)
            if item is None:
                item = Session(secrets.token_urlsafe(32))
                self.sessions[item.id] = item
                while len(self.sessions) > MAX_SESSIONS:
                    self.sessions.popitem(last=False)
            self.sessions.move_to_end(item.id)
            return item

    def existing_session(self, identity, csrf):
        with self.lock:
            item = self.sessions.get(identity)
            if item is None:
                raise RequestError("Your search session expired. Reload the page before searching again.", 403)
            if not isinstance(csrf, str) or not secrets.compare_digest(item.csrf, csrf):
                raise RequestError("Reload the page before trying again.", 403)
            self.sessions.move_to_end(identity)
            return item

    def health(self):
        with self.lock:
            return dict(phase=self.phase)

    def _engine(self):
        if self.engine is None:
            self.engine = self.engine_factory()
        return self.engine

    def start(self):
        with self.lock:
            if self.warm_thread is not None:
                return
            self.phase = "preparing"
            self.warm_thread = threading.Thread(target=self._warm, name="search-warmup", daemon=True)
            self.warm_thread.start()

    def _warm(self):
        with self.gate:
            try:
                self._engine().prepare(METHOD, use_inverted=True, use_postgres=True)
                phase = "ready"
            except Exception:
                phase = "unavailable"
            with self.lock:
                self.phase = phase

    def feedback(self, session):
        if session.result is None:
            return {}, True
        try:
            return self.feedback_store.latest(session.id, session.result["query"]), True
        except (OSError, ValueError, sqlite3.Error):
            return {}, False

    def bootstrap(self, session):
        with self.lock:
            votes, available = self.feedback(session)
            return dict(csrf=session.csrf, health=self.health(), result=session.public,
                        votes=votes, feedback_available=available)

    def search(self, session, query):
        if not isinstance(query, str) or not query.strip():
            raise RequestError("Enter a research question to search.")
        if len(query) > 8000:
            raise RequestError("Please keep your research question under 8,000 characters.")
        if not self.gate.acquire(blocking=False):
            raise RequestError("The collection is preparing or another search is running. Please try again shortly.", 409)
        try:
            with self.lock:
                self.phase = "searching"
            # Exactly the call used in the preserved Streamlit app.
            result = self._engine().search(METHOD, query, RESULT_LIMIT,
                compare_versions=False, use_inverted=True, use_postgres=True)
            if result.get("model") != METHOD or result.get("comparison_requested", False):
                raise ValueError("Unexpected search method")
            public = present_result(result, secrets.token_urlsafe(24))
            if len(json.dumps(public, ensure_ascii=False, allow_nan=False).encode()) > MAX_RESULT_BYTES:
                raise ValueError("Result exceeded transport bound")
            context = hashlib.sha256(json.dumps(dict(query=result["query"], search_model=METHOD,
                display_model=LABEL, papers=[(p["document_id"], p["rank"], p.get("score")) for p in result["results"]],
                prompt_version=result.get("haiku_trace", {}).get("prompt_version")),
                ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()
            with self.lock:
                session.result, session.public, session.context = result, public, context
                self.phase = "ready"
                return self.bootstrap(session)
        except RequestError:
            raise
        except Exception:
            with self.lock:
                self.phase = "unavailable"
            raise RequestError("We couldn't complete this search. Please try again. Your previous results are still available.", 503) from None
        finally:
            self.gate.release()

    def vote(self, session, payload):
        with self.lock:
            result = session.result
            if result is None or payload.get("result_id") != session.public["result_id"]:
                raise RequestError("These results are no longer current. Reload the page before leaving feedback.", 409)
            paper = next((p for p in result["results"] if p["document_id"] == payload.get("paper_id")), None)
            if paper is None or payload.get("label") not in {"useful", "not_useful"}:
                raise RequestError("Choose Useful or Not useful for a paper in these results.")
            try:
                self.feedback_store.record(session_id=session.id, query=result["query"],
                    paper_id=paper["document_id"], label=payload["label"], search_model=METHOD,
                    display_model=LABEL, displayed_rank=int(paper["rank"]), result_context=session.context,
                    cached_result=bool(result.get("result_cache", {}).get("hit")))
                votes, available = self.feedback(session)
                if not available:
                    raise OSError("Feedback read failed")
                return dict(votes=votes, feedback_available=True)
            except (OSError, ValueError, sqlite3.Error):
                raise RequestError("Feedback couldn't be saved. Please try again.", 503) from None

    def close(self):
        with self.gate:
            if self.engine is not None:
                self.engine.close()
