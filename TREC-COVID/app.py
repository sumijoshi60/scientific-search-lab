"""Journal/library presentation of the fixed TREC-COVID search pipeline."""

from base64 import b64encode
from html import escape
from pathlib import Path

import streamlit as st

from streamlit_dedup_engine import METHOD as UNIQUE_METHOD, LABEL as UNIQUE_LABEL
from streamlit_dedup_engine import DedupCachedSearch as CachedSearch
from feedback_ui import load_feedback, render_feedback, group_context

DEFAULT_SEARCH_LABEL = UNIQUE_LABEL
PAGE_SIZE = 5
RANKED_RESULT_LIMIT = 100
ASSETS = Path(__file__).resolve().parent / "assets"
EXAMPLE_QUERY = "what evidence is there for dexamethasone as a treatment for COVID-19?"


@st.cache_data(show_spinner=False)
def interface_styles(asset_stamps):
    """Serve the approved font locally; styling never contacts a font CDN."""
    css = (ASSETS / "journal.css").read_text()
    for subset in ("latin", "latin-ext"):
        font = (ASSETS / "fonts" / f"source-serif-4-{subset}.woff2").read_bytes()
        css = css.replace(f"__SERIF_{subset.upper().replace('-', '_')}__", b64encode(font).decode("ascii"))
    return css


def use_example_query():
    """Fill the question without submitting a search or changing its settings."""
    st.session_state["trec_query"] = EXAMPLE_QUERY


def show_more_papers():
    """Reveal the completed ranking; never invoke retrieval, models or APIs."""
    available = len(st.session_state.get("trec_result", {}).get("results", []))
    shown = st.session_state.get("trec_visible_papers", PAGE_SIZE)
    st.session_state["trec_visible_papers"] = min(shown + PAGE_SIZE, available)


def render_footer():
    st.markdown('<footer class="library-footer"><span>TREC-COVID research collection</span>'
                '<span>A fixed archive of scientific literature.</span></footer>', unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_engine(engine_revision="publication_unique_v2"):
    return CachedSearch()


def render_papers(result, papers):
    """Display the original paper records without changing their order or scores."""
    context = group_context(result, papers, result["model"])
    for paper in papers:
        with st.container(key=f"paper_{paper['rank']}"):
            title = escape(paper["title"] or "Untitled paper")
            rank = int(paper["rank"])
            st.markdown(f'<h2 class="paper-title"><span class="paper-rank">{rank:02d}</span> '
                        f'<span>{title}</span></h2>', unsafe_allow_html=True)
            st.markdown(f'<p class="paper-meta">TREC-COVID · Paper {escape(str(paper["document_id"]))}</p>',
                        unsafe_allow_html=True)
            text = paper["text"] or ""
            if text:
                excerpt = text[:260]
                if len(text) > 260:
                    excerpt = excerpt.rsplit(" ", 1)[0] + "…"
                st.markdown(f'<p class="paper-excerpt">{escape(excerpt)}</p>', unsafe_allow_html=True)
            with st.expander("Read abstract"):
                st.write(text or "No abstract is provided for this paper in the dataset.")
            with st.container(key=f"paper_feedback_{rank}"):
                render_feedback(paper, result, result["model"], context)


def render_search_details(result):
    """Keep run information available below the papers, without tuning controls."""
    cache = result.get("result_cache", {})
    trace = result.get("haiku_trace", {})
    with st.expander("Search details"):
        st.write("Search method: " + DEFAULT_SEARCH_LABEL)
        st.write("Papers and indexes: PostgreSQL. One result per verified publication.")
        st.write("The fixed method retrieves candidates, ranks up to 100 unique papers locally, and reorders the top 20 online. Papers are shown five at a time; showing more does not run the search again.")
        if cache.get("hit"):
            st.write(f"These are saved results. Their original search took {cache['original_request_seconds']:.2f} seconds; this request made no new paid API call.")
        if trace:
            cost = trace.get("estimated_cost_usd")
            label = f"${float(cost):.6f}" if cost is not None else "Unknown; an interrupted request may have been billed."
            st.write(("Original search API cost: " if cache.get("hit") else "Estimated API cost: ") + label)
            st.write(f"API attempts: {trace.get('api_calls', 0)}. Corrective retry: {'yes' if trace.get('retried') else 'no'}.")
            if trace.get("fallback") and trace.get("reason"):
                st.write("Online ranking status: " + trace["reason"])
        st.write("An invalid online ranking permits one corrective retry, then the complete local ranking is retained. The existing spending limits remain $0.02 per search and $0.50 per running search engine; restarting the engine resets that app limit.")
        st.write("Feedback is saved separately and does not change these rankings. This is a fixed TREC-COVID research corpus; relevance does not establish whether a scientific claim is true.")


def main():
    st.set_page_config(page_title="Scientific Search · TREC-COVID", layout="centered")
    st.set_option("client.toolbarMode", "viewer")
    style_files = [ASSETS / "journal.css"] + [ASSETS / "fonts" / f"source-serif-4-{subset}.woff2" for subset in ("latin", "latin-ext")]
    st.markdown(f"<style>{interface_styles(tuple(path.stat().st_mtime_ns for path in style_files))}</style>", unsafe_allow_html=True)
    feedback_action = st.session_state.pop("_trec_feedback_action", False)
    previous = st.session_state.get("trec_result")
    # Ignore any other method left in a pre-cleanup browser session. The public
    # interface never reads algorithm/backend/count choices from widget state.
    if previous and (previous.get("model") != UNIQUE_METHOD or previous.get("comparison_requested", False)):
        st.session_state.pop("trec_result", None)
        previous = None

    st.markdown('<header class="library-header"><span class="library-brand">Scientific Search</span>'
                '<span class="library-collection">TREC-COVID collection</span></header>', unsafe_allow_html=True)
    introduction = st.empty()
    if previous is None:
        with introduction.container():
            st.markdown('<div class="library-intro"><h1>A question is a good<br class="desktop-break"> place to start.</h1>'
                        '<p>Explore 171,332 scientific paper titles and abstracts.<br class="desktop-break"> '
                        'Ask a question. Find the research behind it.</p></div>', unsafe_allow_html=True)
    with st.form("trec_search_form", border=False):
        question, action = st.columns([0.8, 0.2], vertical_alignment="bottom")
        with question:
            query = st.text_area("Your research question", placeholder="What would you like to find out?", height=130, key="trec_query")
        with action:
            submitted = st.form_submit_button("Search", type="primary", width="stretch")
        st.caption("Uncached searches may send your query and candidate abstracts to Anthropic for ranking. Typical measured API cost: about $0.001 per search.")

    if submitted:
        if not query.strip():
            st.warning("Enter a scientific query to search.")
        else:
            try:
                with st.spinner("Searching papers…"):
                    result = get_engine().search(
                        UNIQUE_METHOD, query, RANKED_RESULT_LIMIT,
                        compare_versions=False, use_inverted=True, use_postgres=True,
                    )
                result["display_model"] = DEFAULT_SEARCH_LABEL
                # Commit only a successful replacement. Blank input or a failed
                # search must leave the last completed result available to read.
                st.session_state["trec_result"] = result
                st.session_state["trec_visible_papers"] = PAGE_SIZE
            except (OSError, ValueError, ImportError, KeyError, TypeError, TimeoutError):
                message = "We couldn't complete this search. Please try again."
                if previous:
                    message += " Your previous results are still available below."
                st.error(message)
    elif not feedback_action and previous is None:
        try:
            with st.spinner("Preparing search…"):
                get_engine().prepare(UNIQUE_METHOD, use_inverted=True, use_postgres=True)
            st.caption("Ready to search.")
        except (OSError, ValueError, ImportError, KeyError, TypeError, TimeoutError):
            st.error("Search is temporarily unavailable. Please try again shortly.")

    result = st.session_state.get("trec_result")
    if result is None:
        with st.container(key="example_question"):
            st.caption("Try a question from the collection")
            st.button(EXAMPLE_QUERY, type="tertiary", on_click=use_example_query)
        render_footer()
        return
    introduction.empty()
    load_feedback(result)
    total = len(result["results"])
    shown = min(st.session_state.get("trec_visible_papers", PAGE_SIZE), total)
    papers = result["results"][:shown]
    with st.container(key="results_heading"):
        st.title("Papers for your question")
    if query.strip() != result["query"]:
        st.write(f"Last completed search: {result['query']}")
    seconds = result["request_latency_seconds"]
    st.write(f"Showing {shown} of {total} {'paper' if total == 1 else 'papers'} · {seconds:.2f} seconds")
    if result.get("result_cache", {}).get("hit"):
        st.info("Saved search results. No new API charge.")
    if result.get("haiku_trace", {}).get("fallback"):
        st.warning("Showing the local ranking because the final online ranking step was unavailable.")
    if not papers:
        st.info("No matching papers found. Try different words or a more descriptive query.")
    else:
        render_papers(result, papers)
        if shown < total:
            with st.container(key="more_papers"):
                remaining = min(PAGE_SIZE, total - shown)
                st.button(f"Show {remaining} more {'paper' if remaining == 1 else 'papers'}",
                          key="trec_show_more", on_click=show_more_papers, width="stretch")
        else:
            st.caption(f"All {total} available {'paper is' if total == 1 else 'papers are'} shown.")
    render_search_details(result)
    render_footer()


if __name__ == "__main__":
    main()
