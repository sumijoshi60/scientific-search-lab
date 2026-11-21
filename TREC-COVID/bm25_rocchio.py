"""BM25 with Rocchio-style positive pseudo-feedback (a weighted-term adaptation).

Document feedback lives in TF-IDF space. Final scoring is weighted BM25, not
cosine Rocchio. Functions are split so large indexes can be loaded separately.
"""

import heapq
import math

import numpy as np
from scipy import sparse

from exploratory_models import assemble
from tfidf_pipeline import select_scores


def feedback_weights(tfidf, query, feedback_ids, stop_words, expansion_terms=20, beta=0.2):
    if not math.isfinite(beta) or beta < 0 or expansion_terms < 0:
        raise ValueError("Nonnegative finite beta and term count required")
    if len(feedback_ids) != len(set(feedback_ids)):
        raise ValueError("Feedback IDs must be unique")
    tokens = tfidf.vectorizer.build_analyzer()(query)
    trace = dict(query=query, original_tokens=tokens, feedback_ids=list(feedback_ids),
                 added_terms=[], feedback_terms=[], filtered_feedback_terms=[],
                 beta=beta, expansion_terms=expansion_terms,
                 weight_rule="Feedback total = beta * original token count; distribute by retained TF-IDF centroid L1 mass")
    if not tokens or not feedback_ids or beta == 0:
        return trace
    rows = {doc:i for i,doc in enumerate(tfidf.ids)}
    selected = tfidf.matrix[[rows[d] for d in feedback_ids]]
    centroid = (sparse.csr_matrix(np.full((1,len(feedback_ids)),1/len(feedback_ids))) @ selected).tocsr()
    terms = tfidf.vectorizer.get_feature_names_out()
    original = set(tokens)
    candidates = []
    for col, weight in zip(centroid.indices, centroid.data):
        term = str(terms[col])
        if term in stop_words or len(term) <= 1:
            trace["filtered_feedback_terms"].append(term)
        elif weight > 0:
            candidates.append((term,float(weight)))
    extra = heapq.nsmallest(expansion_terms, (p for p in candidates if p[0] not in original),
                           key=lambda p:(-p[1],p[0]))
    kept = original | {t for t,_ in extra}
    retained = [(t,w) for t,w in candidates if t in kept]
    total = math.fsum(w for _,w in retained)
    if total == 0:
        return trace
    weights = {t:beta*len(tokens)*w/total for t,w in retained}
    trace["feedback_terms"] = [dict(term=t,weight=weights[t],mean_feedback_tfidf=w)
                               for t,w in sorted(retained)]
    trace["added_terms"] = [dict(term=t,weight=weights[t],mean_feedback_tfidf=w) for t,w in extra]
    return trace


def weighted_search(bm25, query, trace, top_k=100):
    if top_k < 1:
        raise ValueError("top_k must be positive")
    tokens = bm25.analyzer(query)
    if tokens != trace["original_tokens"] or query != trace["query"]:
        raise ValueError("Query or tokenizer differs from feedback construction")
    # Identical original token order preserves the exact baseline at beta=0.
    scores = bm25.bm25.get_scores(tokens)
    for item in trace["feedback_terms"]:
        weight = item["weight"]
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("Invalid feedback weight")
        scores += weight * bm25.bm25.get_scores([item["term"]])
    return assemble(bm25, select_scores(scores, bm25.ids, top_k))
