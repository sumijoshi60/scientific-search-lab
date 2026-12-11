# TREC-COVID Scientific Search

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

The project owner is learning and demonstrating scientific information retrieval. The public search screen serves people who want to ask a research question and read matching scientific papers.

## Product Purpose

Search the fixed TREC-COVID collection of 171,332 paper titles and abstracts. Show papers, their abstracts and usefulness feedback through the approved custom HTML interface. Preserve the existing Streamlit version as a separate runnable interface.

## Operating Context

The app runs locally on the owner's Mac. Deployment is a future objective; hosting and public access have not been selected. SciFact and the separate country-search project must be preserved.

## Capabilities and Constraints

The user has finalized one default: PostgreSQL-backed BM25, early publication deduplication, MiniLM, then Haiku. Users enter a question; they do not choose algorithms. Initially show five papers, with a Show more action revealing five more from the completed ranking, up to 100. Keep candidate depths, FP32, batch size 8, clearer Haiku prompt, top 20, cache limits, validation, one retry, fallback and spending limits unchanged during visual work. Feedback is recorded separately and does not train or alter the ranking.

## Brand Commitments

The user approved the journal/library search and results design and its custom HTML preview. The connected custom frontend inherits that style; the Streamlit interface and a byte-for-byte snapshot remain saved. Keep the fixed search method hidden behind the simple question-and-papers flow.

## Evidence on Hand

Saved original-50-query rankings and paper records are under `results/publication_dedup_v1/official50_v1/`. Existing evaluations are research evidence, not live performance guarantees. Authors, dates, source links and confidence scores must not be invented when absent from records.

## Product Principles

- Make the question and papers the primary task.
- Keep research controls in the separate preserved laboratory interface.
- Disclose online processing and distinguish cached results from new requests.
- Keep the last completed results available after an empty or failed replacement search.
- Preserve reproducible search settings and historical evaluation artifacts.
