# Useful / Not useful feedback in TREC-COVID

Every displayed paper now has Useful and Not useful buttons in normal search and Compare columns. The current choice is highlighted and disabled until the opposite choice is made. A saved vote applies to the query/paper pair within the anonymous browser session, so the same paper shows the same choice across columns. Clicking a different judgment appends a new event; repeated identical judgments are suppressed transactionally. Ordinary reruns do not write feedback.

Feedback is persisted separately in `TREC-COVID/.feedback/usefulness.sqlite3`, with directory/file permissions0700/0600. The entire directory is Git-ignored. It is independent of the100-entry result cache and is not subject to that cache's eviction or expiry rules. No synthetic test judgments were inserted into the real database.

Each event records actual displayed query, original paper ID, Useful/Not useful label, UTC timestamp, anonymous session UUID, selected search model, displayed comparison model, paper rank, result-context hash and whether the displayed response came from cache. The query is taken from the saved displayed search response, not an edited-but-unsubmitted query input. No title/abstract copies, API keys, account identities or unrelated analytics are stored.

Anonymous session IDs are not permanent user identities. A new browser session can submit another judgment. The log preserves changes, so a later learning/export step must select the latest applicable judgment and review/deduplicate samples rather than count every click as an independent training label. Feedback on one paper does not judge unclicked papers.

The UI only records judgments. It does not call a training service, change scoring, boost papers, rewrite official qrels, update models or alter displayed/cached paper records. Feedback callbacks skip the app's ordinary preparation branch and never submit the search form. Failure to write displays a feedback-specific message, retains the previous saved vote and leaves the displayed result unchanged.

Sixteen tests passed, including real SQLite writes in temporary databases, persistence across reopening, vote changes/history, duplicate suppression, normal and Compare interfaces, overlapping paper IDs with unique widget keys, cached-result provenance, query attribution despite pending unsent edits, and write failure. Tests checked full displayed-response equality and unchanged search/preparation call counts during feedback actions. Existing cache, ranking-replay and client checks also passed. No live search or paid API call was needed.

All72 protected search/model/client/cache implementation and saved ranking/evaluation files remained unchanged. Only app presentation/wiring, feedback storage/UI helpers, tests, README and Git ignore rules changed. The prior app and README are in `previous/`.

The existing result-cache fingerprint conservatively includes app and Python source files, so deployment of the UI update can cause a one-time miss for earlier cached requests. No cache payload was rewritten or deleted. Subsequent feedback writes are outside fingerprinted paths and do not invalidate cached results. Any fresh Haiku call still has its existing output variability; the feedback code itself does not change ranking.

The app was restarted on http://127.0.0.1:8503. Evidence: `ui_verification.json`, `preservation.json`, `protected_before.json`. Implementation: `feedback_store.py`, `feedback_ui.py`, `app.py`; tests: `test_usefulness_feedback.py`. Feedback is being collected only; it is not yet used for learning.
