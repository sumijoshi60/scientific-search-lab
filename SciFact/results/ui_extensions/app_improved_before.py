"""Search with the improved candidate by default; original baseline remains selectable."""

import hashlib

import streamlit as st

from improved_search import ImprovedSearchEngine
from search import ROOT, SearchEngine


IMPROVED = "Improved — log TF + stemming"
BASELINE = "Original baseline"


@st.cache_resource(show_spinner=False)
def load_engine(model_name, fingerprint):
    return ImprovedSearchEngine() if model_name == IMPROVED else SearchEngine()


def main():
    st.set_page_config(page_title="SciFact Search", page_icon="🔎", layout="centered")
    st.title("SciFact Search")
    st.write("Find scientific papers across 5,183 titles and abstracts.")
    st.caption("Cosine scores measure text similarity, not a percentage of correctness. Papers may support or contradict your query.")
    with st.form("search_form"):
        model_name = st.selectbox("Search version", [IMPROVED, BASELINE], key="search_version")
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
                    path = (ROOT / "results/experiments/tfidf_log_stemming/summary.json" if model_name == IMPROVED
                            else ROOT / "data/index/tfidf_baseline/build_config.json")
                    fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
                    result = load_engine(model_name, fingerprint).search(query.strip(), top_k=top_k)
                    result["display_model"] = model_name
                    st.session_state["search_result"] = result
            except (OSError, ValueError, ImportError) as error:
                st.error("The search model could not be loaded. Check the setup instructions in README.md, or select Original baseline.")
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
    st.caption(f"{result['returned']} papers · Search time: {result['latency_seconds'] * 1000:.1f} ms (excludes model loading)")
    for paper in result["results"]:
        st.divider()
        st.subheader(f"{paper['rank']}. {paper['title']}")
        st.caption(f"Paper ID: {paper['document_id']} · Cosine similarity: {paper['score']:.4f}")
        with st.expander("Read abstract", expanded=paper["rank"] == 1):
            st.write(paper["text"])


if __name__ == "__main__":
    main()
