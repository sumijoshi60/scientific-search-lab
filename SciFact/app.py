"""Minimal Streamlit interface for the existing SciFact search engine."""

import hashlib

import streamlit as st

from search import ROOT, SearchEngine


@st.cache_resource(show_spinner=False)
def load_engine(index_fingerprint):
    # A rebuilt configuration gets a new cache key. SearchEngine validates the files.
    return SearchEngine()


def main():
    st.set_page_config(page_title="SciFact Search", page_icon="🔎", layout="centered")
    st.title("SciFact Search")
    st.write("Find scientific papers across 5,183 titles and abstracts.")
    st.caption("Ranked by TF-IDF and cosine similarity. A matching paper may support or contradict your query.")

    with st.form("search_form"):
        query = st.text_area("Scientific query", placeholder="For example: diffusion imaging newborn brain", height=100)
        top_k = st.selectbox("Number of results", options=[5, 10, 20], index=0)
        submitted = st.form_submit_button("Search", type="primary")

    if submitted:
        st.session_state.pop("search_result", None)
        if not query.strip():
            st.warning("Enter a scientific query to search.")
        else:
            try:
                with st.spinner("Searching papers…"):
                    fingerprint = hashlib.sha256((ROOT / "data" / "index" / "tfidf_baseline" / "build_config.json").read_bytes()).hexdigest()
                    engine = load_engine(fingerprint)
                    st.session_state["search_result"] = engine.search(query.strip(), top_k=top_k)
            except (OSError, ValueError) as error:
                st.error("The search index could not be loaded. Check the setup and rebuild instructions in README.md.")
                with st.expander("Error details"):
                    st.text(str(error))

    result = st.session_state.get("search_result")
    if result is None:
        return
    if not result["results"]:
        st.info("No matching papers found. Try different words or a more descriptive query.")
        return

    st.subheader("Search results")
    st.write(f"Results for: {result['query']}")
    st.caption(f"{result['returned']} papers · Search time: {result['latency_seconds'] * 1000:.1f} ms (excludes index loading)")
    for paper in result["results"]:
        st.divider()
        st.subheader(f"{paper['rank']}. {paper['title']}")
        st.caption(f"Paper ID: {paper['document_id']} · Cosine similarity: {paper['score']:.4f}")
        with st.expander("Read abstract", expanded=paper["rank"] == 1):
            st.write(paper["text"])


if __name__ == "__main__":
    main()
