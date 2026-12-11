# Journal/library frontend

Applied the user's approved search/results mockup to `TREC-COVID/app.py`. The app now uses warm paper, dark ink, muted teal, local Source Serif 4 headings and unboxed reading rows. Papers show their original titles, quiet ranks, corpus IDs, short excerpts and expandable complete abstracts. Native feedback, error recovery and read-only search details remain available. An example question fills the input without submitting.

## Preserved interface

`previous/app.py` is an exact copy of the immediately preceding interface. SHA-256: `a6e16fcf5e5237b8c5ed371ebf1c5022ca6cfddff053766fba8daecca9da6629`.

The previous README and frontend tests are saved beside it. `app_lab.py` remains unchanged as the separate research interface. Restore the saved interface by copying `previous/app.py` over the main app and restarting Streamlit.

## Search unchanged

The original and new app's search/prepare calls match as Python syntax trees. The fixed method remains `minilm_haiku_unique`, with five displayed papers, Compare disabled, inverted BM25 enabled and PostgreSQL enabled. Candidate selection, model settings, Haiku prompt/depth, cache, validation, one corrective retry, fallback and cost limits are untouched. Hashes of 279 protected backend, requirements and other-app source files match the pre-change snapshot.

The existing conservative cache revision includes app source code. A frontend code change can invalidate earlier cache keys; the cache policy and saved evaluation rankings have not changed.

## Verification

- 38 targeted regression tests passed: fixed frontend, unique-publication routing, complete-result cache, Haiku preparation/transport/retry/fallback, connection reuse and feedback storage.
- The final nine frontend tests passed after the final heading/focus adjustments.
- All 50 saved official-query results were replayed through the UI. Paper records, order, scores, stage rankings and traces matched exactly.
- Rendered desktop 1280×900 and phone 390×844 search/results views were inspected. No horizontal overflow; complete abstracts and feedback were exercised with saved records and an isolated test database.
- Static design detector: no findings. Independent finish-review disposition: **ship**, no material fixes.
- No paid API calls were made for verification. The saved-results preview's 6.35-second value is historical, not a new latency measurement.
- Local fonts include their official source metadata and SIL Open Font License. No font CDN is contacted by the running app.

Current screen evidence is in `.impeccable/review/journal-frontend/` at workspace root. `protocol.json`, `verification.json`, `protected_before.json`, `regression_tests.log`, `final_frontend_tests.log` and `detector.json` record the checks. The main app remains on port 8503; the isolated preview server was stopped and its test feedback database removed.
