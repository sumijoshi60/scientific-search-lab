"""Search with the improved candidate by default; original baseline remains selectable."""

import hashlib
import subprocess
from time import perf_counter

import streamlit as st

from improved_search import ImprovedSearchEngine
from search import ROOT, SearchEngine


IMPROVED = "Improved — log TF + stemming"
BASELINE = "Original baseline"
BM25 = "BM25"
EXTENSIONS = {"BM25 + feedback": "bm25_feedback", "Hybrid — BM25 + semantic": "hybrid",
              "Hybrid + TinyBERT": "tinybert"}


@st.cache_resource(show_spinner=False)
def get_extension_engine():
    from streamlit_extensions import PersistentExtensions
    return PersistentExtensions()


@st.cache_resource(show_spinner=False)
def load_engine(model_name, fingerprint):
    if model_name == BM25:
        from extension_methods import load_lexical
        return load_lexical("bm25")
    return ImprovedSearchEngine() if model_name == IMPROVED else SearchEngine()


def main():
    st.set_page_config(page_title="SciFact Search", page_icon="🔎", layout="centered")
    st.title("SciFact Search")
    st.write("Find scientific papers across 5,183 titles and abstracts.")
    st.caption("Scores are specific to each search method, not percentages of correctness. Papers may support or contradict your query.")
    with st.form("search_form"):
        model_name = st.selectbox("Search version", [IMPROVED, BASELINE, BM25, *EXTENSIONS], key="search_version")
        query = st.text_area("Scientific query", placeholder="For example: diffusion imaging newborn brain", height=100)
        top_k = st.selectbox("Number of results", [5, 10, 20], key="result_count")
        submitted = st.form_submit_button("Search", type="primary")
    if submitted:
        st.session_state.pop("search_result", None)
        if not query.strip():
            st.warning("Enter a scientific query to search.")
        else:
            try:
                with st.spinner("Searching papers…"):
                    request_started = perf_counter()
                    if model_name in EXTENSIONS or model_name == BM25:
                        result = get_extension_engine().search(query.strip(), EXTENSIONS.get(model_name,"bm25"), top_k=top_k)
                    else:
                        path = (ROOT / "results/experiments/tfidf_log_stemming/summary.json" if model_name == IMPROVED
                                else ROOT / "results/experiments/bm25/summary.json" if model_name == BM25
                                else ROOT / "data/index/tfidf_baseline/build_config.json")
                        from extension_methods import TREC  # Also exposes the shared runtime module path.
                        from persistent_neural_client import file_signature
                        assets = ([path, path.parent / "model.joblib", ROOT / "data/raw/corpus.parquet"]
                                  if model_name == IMPROVED else
                                  [path, path.parent / "vectorizer.joblib", path.parent / "document_matrix.npz",
                                   path.parent / "document_ids.json", ROOT / "data/raw/corpus.parquet"])
                        fingerprint = (hashlib.sha256(path.read_bytes()).hexdigest(), file_signature(assets))
                        engine = load_engine(model_name, fingerprint)
                        if model_name == BM25:
                            started = perf_counter()
                            rows = engine.search(query.strip(), top_k=top_k)
                            result = dict(query=query.strip(), results=rows, returned=len(rows),
                                          latency_seconds=perf_counter()-started, score_kind="BM25 score")
                        else:
                            result = engine.search(query.strip(), top_k=top_k)
                        result["timing_note"] = "excludes model loading"
                        result.setdefault("score_kind", "Cosine similarity")
                    result["request_latency_seconds"] = perf_counter()-request_started
                    result["display_model"] = model_name
                    st.session_state["search_result"] = result
            except (OSError, ValueError, ImportError, TimeoutError, subprocess.CalledProcessError) as error:
                st.error("This search could not run. Try another search version; error details are available below.")
                with st.expander("Error details"):
                    st.text(str(error))
    result = st.session_state.get("search_result")
    if result is None:
        return
    st.caption(f"Search version used: {result['display_model']}")
    if not result["results"]:
        st.info("No matching papers found. Try different words or a more descriptive query.")
        return
    st.subheader("Search results")
    st.write(f"Results for: {result['query']}")
    st.caption(f"{result['returned']} papers · Search request: {result['request_latency_seconds'] * 1000:.1f} ms (includes loading on first use; excludes browser rendering)")
    st.caption("Models load on first use and stay ready while the Streamlit server runs.")
    trace = result.get("trace")
    if trace and trace.get("added_terms"):
        with st.expander("Words added by feedback"):
            st.write(", ".join(term["term"] for term in trace["added_terms"]))
            st.caption("These words come from the first five BM25 results, which are assumed relevant.")
    if result.get("score_kind") == "Raw TinyBERT logit":
        st.caption("TinyBERT reorders hybrid’s top 100. Negative scores are valid and are not probabilities.")
    for paper in result["results"]:
        st.divider()
        st.subheader(f"{paper['rank']}. {paper['title']}")
        st.caption(f"Paper ID: {paper['document_id']} · {result.get('score_kind', 'Cosine similarity')}: {paper['score']:.4f}")
        if paper.get("hybrid_rank") is not None:
            st.caption(f"Before TinyBERT: hybrid rank {paper['hybrid_rank']} → current rank {paper['rank']}")
        with st.expander("Read abstract", expanded=paper["rank"] == 1):
            st.write(paper["text"])


if __name__ == "__main__":
    main()
