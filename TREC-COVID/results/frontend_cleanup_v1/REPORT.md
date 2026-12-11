# Fixed-default frontend cleanup

The main TREC-COVID app now has a query box and Search button. The algorithm,
result-count, Compare and backend controls are absent. The chosen search route
and its settings are unchanged: PostgreSQL-built multifield BM25 pool1000 → first100
verified unique publications → MiniLM FP32/MPS/batch8/512 tokens → clearer-prompt
Haiku top20, unchanged validation/one-retry/fallback and spending limits. The
existing five-result display, cache and feedback policy are retained.

## Interface

- Query first; concise paid-query transmission/cost disclosure at submission.
- Papers follow one compact count/time summary. Abstracts and existing feedback remain.
- Read-only Search details are below the papers; no hidden tuning controls.
- Cache/fallback states are visible. Errors and blank input preserve the last successful result.
- If edited text differs from completed results, the completed query is identified.
- Native restrained styling retained, with a centered reading column, smaller phone heading,
  reduced top spacing, readable captions and the developer Deploy button hidden.
- Publication/source-link additions, feedback undo and comparison redesign were not added.

## Preserved interface

`TREC-COVID/app_lab.py` is a byte-identical copy of the pre-cleanup `app.py`.
Original source/docs/tests are also saved under `previous/`. Existing historical
interface tests now target that lab script rather than the fixed main frontend.
SciFact and Country Search files, rankers, model/prompt/cache/feedback code and
saved evaluation artifacts covered by the753-file manifest stayed unchanged.

Run the saved lab separately:

```sh
SciFact/.venv/bin/python -m streamlit run TREC-COVID/app_lab.py --server.address=127.0.0.1 --server.port=8504 --server.headless=true --browser.gatherUsageStats=false --server.fileWatcherType=none
```

## Validation

34 targeted regression tests passed; the final8 frontend tests also passed.
The frontend replayed all50 original saved unique-paper results, preserving every
returned paper record, title, abstract, score, ordering, stage ranking and Haiku trace.
Tests also cover fixed arguments despite stale hidden widget state, no startup search,
cached/fallback states, empty results, recovery and feedback with pending unsent text.
Network inference is blocked in these tests. This is a UI regression replay, not a
fresh live model evaluation or a new accuracy/latency claim.

The real app reached Ready with the fixed form. Fresh browser captures cover1280x900
and390x844. On phone, the query begins near225px and Search near430px, both inside
the first viewport, with no horizontal overflow. A separate localhost preview with
outbound Requests calls blocked used real saved dexamethasone papers to verify
result layout; its first paper begins near671px on phone. The preview was stopped
and its empty test-feedback store removed. No paid generation was made.

Impeccable rendered scans at1280x800 and390x844 found no primary findings.
Phone has one nonblocking word-wrap advisory in the disclosure. This is not a
complete keyboard/screen-reader or all-theme accessibility certification.

The final main app remains at http://127.0.0.1:8503/. Temporary tabs were closed and
viewport overrides reset. No deployment, model tuning or reindexing was performed.
The existing conservative cache fingerprint changes after code edits, so old entries
may miss once; they and historical rankings were not overwritten.

Evidence: `verification.json`, `protected_before.json`, `protocol.json`,
`regression_tests.log`, `final_frontend_tests.log`, `detector/final/`, `screenshots/`.
Result screenshots explicitly use saved evaluation data; their displayed6.35s is the
recorded run's time, not a measurement of this frontend change.
