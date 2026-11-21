"""Local TREC-COVID search with saved models and Rocchio comparison."""

import streamlit as st

from streamlit_engine import LABELS, SingleModelSearch


@st.cache_resource(show_spinner=False)
def get_engine():
    return SingleModelSearch()


def render_papers(papers, score_label):
    for paper in papers:
        st.divider()
        st.subheader(f"{paper['rank']}. {paper['title'] or 'Untitled paper'}")
        st.caption(f"Paper ID: {paper['document_id']} · {score_label}: {paper['score']:.4f}")
        with st.expander("Read abstract", expanded=paper["rank"] == 1):
            st.write(paper["text"] or "No abstract is provided for this paper in the dataset.")


def main():
    st.set_page_config(page_title="TREC-COVID Search", page_icon="🔎", layout="centered")
    st.title("TREC-COVID Search")
    st.write("Search 171,332 scientific paper titles and abstracts.")
    with st.form("trec_search_form"):
        label = st.selectbox("Search version", list(LABELS), key="trec_model")
        query = st.text_area("Scientific query", placeholder="For example: weather conditions and coronavirus transmission", height=100)
        count = st.selectbox("Number of results", [5, 10, 20], key="trec_count")
        submitted = st.form_submit_button("Search", type="primary")
    st.caption("Exploratory versions were compared using reused test queries; their gains need independent confirmation.")
    if submitted:
        st.session_state.pop("trec_result", None)
        if not query.strip():
            st.warning("Enter a scientific query to search.")
        else:
            try:
                with st.spinner("Loading the selected model and searching papers…"):
                    result = get_engine().search(LABELS[label], query, count)
                    result["display_model"] = label
                    st.session_state["trec_result"] = result
            except (OSError, ValueError, ImportError, KeyError, TypeError) as error:
                st.error("The selected search model could not be loaded. Check the local setup or choose another version.")
                with st.expander("Error details"):
                    st.text(str(error))
    result = st.session_state.get("trec_result")
    if result is None:
        return
    st.caption(f"Search version used: {result['display_model']}")
    st.write(f"Results for: {result['query']}")
    if not result["results"]:
        st.info("No matching papers found. Try different words or a more descriptive query.")
        return
    st.caption(f"{len(result['results'])} papers · Search time: {result['latency_seconds']*1000:.1f} ms (excludes model loading)")
    st.caption("BM25 and cosine scores use different scales. Neither is a percentage of correctness.")
    if result["model"] == "rocchio":
        trace = result["rocchio_trace"]
        terms = trace["added_terms"]
        st.write("**Added terms:** " + (", ".join(t["term"] for t in terms) if terms else "No new terms were added."))
        st.caption("Rocchio uses the top 5 first-pass papers as assumed useful feedback, adds up to 20 terms, and searches again. Supplied relevance labels are not used.")
        with st.expander("Show feedback papers and term weights"):
            st.write("**First-pass feedback papers**")
            st.table([{"Paper ID": d["document_id"], "Title": d["title"],
                       "First-pass cosine": d["first_pass_cosine"]} for d in result["feedback_papers"]])
            if terms:
                st.write("**Extra feature weights in the expanded query**")
                st.table([{"Added term": t["term"], "Expanded query weight": t["normalized_query_weight"]} for t in terms])
        st.caption("Compare the paper order below. Cosines refer to different query vectors; a larger score alone does not mean better relevance.")
        original, expanded = st.columns(2)
        with original:
            st.subheader("Original TF-IDF")
            st.caption(f"{len(result['original_results'])} papers · {result['original_latency_seconds']*1000:.1f} ms (excludes loading)")
            render_papers(result["original_results"], "Cosine similarity")
        with expanded:
            st.subheader("TF-IDF + Rocchio")
            st.caption(f"{len(result['results'])} papers · {result['latency_seconds']*1000:.1f} ms for both Rocchio passes (excludes loading and the separate comparison)")
            render_papers(result["results"], "Cosine similarity")
        return
    st.subheader("Search results")
    render_papers(result["results"], result["score_label"])


if __name__ == "__main__":
    main()
