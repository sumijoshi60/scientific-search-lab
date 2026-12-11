"""Local TREC-COVID search with saved models and Rocchio comparison."""

import streamlit as st

from streamlit_ettin_engine import LABELS,WARM_METHODS,ETTIN_METHODS,EttinStreamlitSearch


@st.cache_resource(show_spinner=False)
def get_engine():
    return EttinStreamlitSearch()


def render_papers(papers, score_label, compact=False):
    for paper in papers:
        st.divider()
        title = f"{paper['rank']}. {paper['title'] or 'Untitled paper'}"
        if compact:
            st.markdown(f"**{title}**")
        else:
            st.subheader(title)
        st.caption(f"Paper ID: {paper['document_id']} · {score_label}: {paper['score']:.4f}")
        if paper.get('bm25_rank') is not None:
            change=paper['bm25_rank']-paper['rank']
            movement=f"Up {change}" if change>0 else f"Down {-change}" if change<0 else "Unchanged"
            st.caption(f"BM25 rank {paper['bm25_rank']} → result {paper['rank']} · {movement}")
        elif paper.get('hybrid_rank') is not None:
            change=paper['hybrid_rank']-paper['rank']
            movement=f"Up {change}" if change>0 else f"Down {-change}" if change<0 else "Unchanged"
            st.caption(f"Hybrid rank {paper['hybrid_rank']} → reranked {paper['rank']} · {movement}")
        with st.expander("Read abstract", expanded=paper["rank"] == 1 and not compact):
            st.write(paper["text"] or "No abstract is provided for this paper in the dataset.")


def main():
    st.set_page_config(page_title="TREC-COVID Search", page_icon="🔎", layout="wide")
    st.title("TREC-COVID Search")
    st.write("Search 171,332 scientific paper titles and abstracts.")
    label = st.selectbox("Search version", list(LABELS), key="trec_model")
    ettin_selected=LABELS[label] in ETTIN_METHODS
    use_inverted = st.checkbox("Use inverted-index BM25",value=True,key="use_inverted_bm25",disabled=ettin_selected,
        help="Speeds up normal BM25, hybrid and TinyBERT searches with the same scoring. Uncheck to use the original implementation. Compare versions and feedback versions retain the original implementation.")
    use_postgres = st.checkbox("Use PostgreSQL paper storage",value=True,key="use_postgres_storage",disabled=ettin_selected,
        help="Normal indexed BM25, semantic, hybrid and TinyBERT use indexes built from PostgreSQL and fetch paper records from the database. Ranking recipes stay the same. Other versions, Compare and the original BM25 backend retain their file-built indexes. Uncheck to use the preserved file-backed search.")
    st.session_state.pop('trec_preparation',None)
    if ettin_selected:
        st.caption('Ettin options use the newer title/abstract BM25 and PostgreSQL. The backend switches above apply to the existing versions.')
    if LABELS[label] in WARM_METHODS and (ettin_selected or not st.session_state.get('compare_versions',False)):
        try:
            with st.spinner('Preparing selected search…'):
                preparation=get_engine().prepare(LABELS[label],use_inverted=use_inverted,use_postgres=use_postgres)
            st.session_state['trec_preparation']=preparation
            st.success('Ready — '+label)
            st.caption(f"Preparation: {preparation['preparation_seconds']:.2f} s total, including {preparation['extra_warmup_seconds']:.2f} s extra warm-up. Reused while these resources stay ready.")
        except (OSError,ValueError,ImportError,KeyError,TypeError,TimeoutError) as error:
            st.error('Ettin preparation failed. Check PostgreSQL or choose another search version.' if ettin_selected else 'Search preparation failed. Retry, or uncheck PostgreSQL paper storage to use saved files.')
            with st.expander('Error details'):st.text(str(error))
            return
    with st.form("trec_search_form"):
        query = st.text_area("Scientific query", placeholder="For example: weather conditions and coronavirus transmission", height=100)
        count = st.selectbox("Number of results", [5, 10, 20], key="trec_count")
        compare = st.checkbox("Compare versions",value=False,key="compare_versions",
            help="For Ettin, show Ettin alone and its 75% / 25% BM25 fusion using one shared model pass. Existing versions retain their previous comparisons, which can take extra time.")
        submitted = st.form_submit_button("Search", type="primary")
    st.caption("Exploratory versions were compared using reused test queries; their gains need independent confirmation.")
    if LABELS[label] in ("semantic", "hybrid", "tinybert"):
        st.caption("Models load on first use and stay ready while the server runs, including when you enter a different query. Hybrid keeps 1,000 candidates per method.")
    if LABELS[label]=='tinybert':
        st.caption("TinyBERT reranks up to 100 hybrid candidates even when only 5, 10 or 20 results are displayed.")
    if ettin_selected:
        st.caption('Ettin reranks up to 100 BM25 candidates even when fewer results are displayed. Both options share one model kept ready while Streamlit runs.')
        if LABELS[label]=='ettin_fusion75':
            st.caption('Final order: 75% Ettin rank influence + 25% BM25 rank influence. These weights are not confidence percentages.')
    if submitted:
        st.session_state.pop("trec_result", None)
        if not query.strip():
            st.warning("Enter a scientific query to search.")
        else:
            try:
                with st.spinner("Loading the selected model and searching papers…"):
                    result = get_engine().search(LABELS[label], query, count,compare_versions=compare,use_inverted=use_inverted,use_postgres=use_postgres)
                    result["display_model"] = label
                    st.session_state["trec_result"] = result
            except (OSError, ValueError, ImportError, KeyError, TypeError, TimeoutError) as error:
                st.error("The selected search model could not be loaded. Check the local setup or choose another version.")
                with st.expander("Error details"):
                    st.text(str(error))
    result = st.session_state.get("trec_result")
    if result is None:
        return
    st.caption(f"Search version used: {result['display_model']}")
    st.caption("Mode used: " + ("Compare versions" if result.get('comparison_requested',True) else "Normal search"))
    if result.get('bm25_backend'):
        st.caption("BM25 implementation used: " + {'inverted':'Inverted index','multifield':'Evaluated title/abstract BM25'}.get(result['bm25_backend'],'Original'))
    st.caption("Paper storage used: " + ("PostgreSQL" if result.get('paper_store')=='postgres' else "Saved files"))
    st.caption("Index build source: " + ("PostgreSQL dataset" if result.get('index_source')=='postgres' else "Original corpus files — preserved version"))
    if result.get('record_lookup'):
        lookup=result['record_lookup']
        st.caption(f"Database lookup: {lookup['sql_seconds']*1000:.1f} ms SQL · {lookup['sql_calls']} batch lookup(s) · {lookup['unique_papers']} papers. Included in current request time.")
    st.write(f"Results for: {result['query']}")
    if not result["results"]:
        st.info("No matching papers found. Try different words or a more descriptive query.")
        return
    st.caption(f"{len(result['results'])} papers · Current search request: {result['request_latency_seconds']*1000:.1f} ms (includes any loading during this request; excludes prior preparation and browser rendering)")
    st.caption("BM25 scores, cosine similarities, RRF scores and reranker logits use different scales. None is a percentage of correctness.")
    if not result.get('comparison_requested',True):
        if result['model']=='tinybert':
            st.caption(f"TinyBERT reranks the same {result['hybrid_candidate_count']} hybrid candidates. Extra comparison searches are skipped.")
        trace=result.get('feedback_trace') or result.get('rocchio_trace')
        if trace:
            with st.expander('Show feedback words'):
                st.write(', '.join(t['term'] for t in trace['added_terms']) or 'No extra terms added.')
        st.subheader('Search results')
        render_papers(result['results'],result['score_label'])
        return
    if result['model'] in ETTIN_METHODS:
        st.caption(f"Both versions use the same {result['candidate_count']} BM25 candidates and share one Ettin scoring pass.")
        for column,(method,title) in zip(st.columns(2),[('ettin','Ettin-32M'),('ettin_fusion75','Ettin + BM25 fusion (75% / 25%)')]):
            with column:
                st.subheader(title)
                data=result['comparisons'][method]
                render_papers(data['results'],data['score_label'],compact=True)
        return
    if result['model']=='tinybert':
        st.caption("TinyBERT scores the query together with each candidate's title and available abstract, then reorders the same hybrid candidate set. The 512-token pair limit preserves the query and truncates paper text when needed.")
        st.caption(f"{result['hybrid_candidate_count']} hybrid candidates retained · Added reranking time: {result['rerank_latency_seconds']*1000:.1f} ms. Timers exclude loading and the extra feedback comparison; shared steps overlap and measurements may be cached.")
        with st.expander('Show TinyBERT rank changes'):
            st.write('All candidates are shown below. Positive change means the paper moved up. Raw logits can be negative.')
            st.dataframe([{'Paper ID':d['document_id'],'Title':d['title'],'Hybrid rank':d['hybrid_rank'],
                'TinyBERT rank':d['reranked_rank'],'Change (positive = up)':d['change'],
                'TinyBERT logit':d['score'],'Paper text truncated':d['paper_truncated']}
                for d in result['rank_movements']],hide_index=True)
        with st.expander('Show BM25 + Rocchio feedback'):
            st.write('**Added terms:** '+(', '.join(t['term'] for t in result['feedback_trace']['added_terms']) or 'None'))
            st.table([{'Paper ID':d['document_id'],'Title':d['title'],'First-pass BM25 score':d['first_pass_bm25_score']}
                      for d in result['feedback_papers']])
        versions=[('bm25','Original BM25'),('bm25_rocchio','BM25 + Rocchio'),
                  ('hybrid','Hybrid retrieval'),('tinybert','Hybrid + TinyBERT')]
        for column,(key,title) in zip(st.columns(4),versions):
            with column:
                data=result['comparisons'][key]
                st.subheader(title)
                st.caption(f"{len(data['results'])} papers · {data['latency_seconds']*1000:.1f} ms retrieval/reranking")
                if data['results']:
                    render_papers(data['results'],data['score_label'],compact=True)
                else:
                    st.info('No matching papers for this method.')
        return
    if result["model"] in ("semantic", "hybrid"):
        st.caption("Semantic retrieval uses pretrained static token embeddings and exact cosine search over the full corpus. It captures learned word associations, with limited word-order/context modeling.")
    if result["model"] == "hybrid":
        st.caption("Hybrid combines plain BM25's top 1,000 papers with semantic search's top 1,000 using RRF (k = 60). Retrieval timers exclude loading; the BM25 pass is shared between columns, so times overlap. The semantic timer may come from the cached search for this query.")
        with st.expander("Show how hybrid ranks are combined"):
            st.write("RRF score = 1 / (60 + BM25 rank) + 1 / (60 + semantic rank). A paper outside a component's top 1,000 receives zero contribution from that component.")
            st.table([{"Paper ID": d["document_id"],"BM25 rank": str(d["bm25_rank"]) if d["bm25_rank"] else "Outside top 1,000",
                       "Semantic rank": str(d["semantic_rank"]) if d["semantic_rank"] else "Outside top 1,000","RRF score":d["rrf_score"]}
                      for d in result["fusion_trace"]])
        with st.expander("Show BM25 + Rocchio feedback"):
            st.write("**Added terms:** " + (", ".join(t["term"] for t in result["feedback_trace"]["added_terms"]) or "None"))
            st.table([{"Paper ID": d["document_id"],"Title":d["title"],"First-pass BM25 score":d["first_pass_bm25_score"]}
                      for d in result["feedback_papers"]])
            if result["feedback_trace"]["feedback_terms"]:
                st.table([{"Term":t["term"],"Feedback weight":t["weight"]} for t in result["feedback_trace"]["feedback_terms"]])
        versions = [("bm25","Original BM25"),("bm25_rocchio","BM25 + Rocchio"),
                    ("semantic","Semantic search"),("hybrid","Hybrid retrieval")]
        for column,(key,title) in zip(st.columns(4),versions):
            with column:
                data = result["comparisons"][key]
                st.subheader(title)
                st.caption(f"{len(data['results'])} papers · {data['latency_seconds']*1000:.1f} ms retrieval")
                if data["results"]:
                    render_papers(data["results"],data["score_label"],compact=True)
                else:
                    st.info("No matching papers for this method.")
        return
    if result["model"] == "bm25_rocchio":
        trace = result["feedback_trace"]
        st.write("**Added terms:** " + (", ".join(t["term"] for t in trace["added_terms"]) or "None"))
        st.caption("BM25 selects 5 feedback papers. Their TF-IDF weights supply up to 20 extra terms after common words and single-letter fragments are filtered. Feedback adds term weight totaling 20% of the original query token count. Supplied relevance labels are not used.")
        with st.expander("Show BM25 feedback papers and term weights"):
            st.table([{"Paper ID": d["document_id"], "Title": d["title"],
                       "First-pass BM25 score": d["first_pass_bm25_score"]} for d in result["feedback_papers"]])
            if trace["feedback_terms"]:
                added = {t["term"] for t in trace["added_terms"]}
                st.table([{"Term": t["term"], "Feedback weight": t["weight"],
                           "Source": "Added term" if t["term"] in added else "Original query term"}
                          for t in trace["feedback_terms"]])
            st.write("**Excluded from feedback:** " + (", ".join(sorted(trace["filtered_feedback_terms"])) or "None"))
        st.caption("Compare paper IDs and order. Expanded scores include extra term contributions; a higher score alone does not prove better relevance. Timers exclude model loading. The original BM25 pass is reused for feedback and comparison.")
        original, expanded = st.columns(2)
        with original:
            st.subheader("Original BM25")
            st.caption(f"{len(result['original_results'])} papers · {result['original_latency_seconds']*1000:.1f} ms")
            render_papers(result["original_results"], "BM25 score")
        with expanded:
            st.subheader("BM25 + Rocchio-style feedback")
            st.caption(f"{len(result['results'])} papers · {result['latency_seconds']*1000:.1f} ms total, including both passes and feedback")
            render_papers(result["results"], "BM25 score")
        return
    if result["model"] == "rocchio_filtered":
        st.caption("Both Rocchio versions use the same first 5 feedback papers and allow up to 20 extra terms. Original feedback weight: 0.5; filtered feedback weight: 0.2. The original query stays intact. Relevance labels are not used.")
        with st.expander("Show shared feedback papers and term weights"):
            st.table([{"Paper ID": d["document_id"], "Title": d["title"],
                       "First-pass cosine": d["first_pass_cosine"]} for d in result["feedback_papers"]])
            for title, trace in [("Original Rocchio", result["comparison_rocchio_trace"]),
                                 ("Filtered Rocchio", result["rocchio_trace"])]:
                st.write(f"**{title}: added term weights**")
                if trace["added_terms"]:
                    st.table([{"Term": t["term"], "Expanded query weight": t["normalized_query_weight"]}
                              for t in trace["added_terms"]])
            removed = result["rocchio_trace"]["filtered_feedback_terms"]
            st.write("**Excluded from feedback:** " + (", ".join(sorted(removed)) or "None"))
        st.caption("Compare paper IDs and order. Cosines use different query vectors and are not percentages of correctness. Each timer excludes loading and the other comparisons; Rocchio timers include both passes.")
        configurations = [
            ("Original TF-IDF", "original_results", "original_latency_seconds", None),
            ("Original Rocchio", "comparison_rocchio_results", "comparison_rocchio_latency_seconds", result["comparison_rocchio_trace"]),
            ("Filtered Rocchio", "results", "latency_seconds", result["rocchio_trace"]),
        ]
        for column, (title, key, timer, trace) in zip(st.columns(3), configurations):
            with column:
                st.subheader(title)
                st.caption(f"{len(result[key])} papers · {result[timer]*1000:.1f} ms")
                if trace is not None:
                    st.write("**Added terms:** " + (", ".join(t["term"] for t in trace["added_terms"]) or "None"))
                else:
                    st.write("**Query:** Original words, no expansion.")
                render_papers(result[key], "Cosine similarity")
        return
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
