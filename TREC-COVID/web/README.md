# Scientific Search — custom frontend

From the workspace root, run:

```sh
SciFact/.venv/bin/python TREC-COVID/web/server.py
```

Open [Scientific Search](http://127.0.0.1:8512/). Stop it with Ctrl+C.
PostgreSQL must be running, the existing local indexes/models must be present,
and the existing private Claude configuration is used on the server only.
No new Python or JavaScript packages are required.

The HTML/CSS/JavaScript interface implements the approved journal/library
preview: a compact question field, ranked paper list, query-word highlighting,
desktop abstract reader, inline reader on phones, dataset-supplied source links,
and five more papers at a time. Useful/Not useful uses the existing feedback
store; an existing vote can be changed to the other label. Feedback never trains
or reranks the search. Reading, revealing papers and leaving feedback do not
retrieve papers or call an LLM.

`service.py` calls `DedupCachedSearch.search` exactly as Streamlit does:

```python
engine.search("minilm_haiku_unique", query, 100,
              compare_versions=False, use_inverted=True, use_postgres=True)
```

The existing engine retains PostgreSQL-built BM25, early unique publications,
MiniLM FP32/batch 8, the clearer Haiku prompt/top 20, validation, one corrective
retry, fallback, connection reuse, model warm-up, and the complete-result cache
(100 entries / 16 MiB, invalidated by backend/model/index/settings revisions).
The existing $0.02/search and $0.50/running-engine spending reservations apply.
The custom app has one long-lived engine. Running both apps creates separate
engine instances and separate in-memory spending caps; both use the same disk
result cache and feedback database. Cached results are labeled and make no paid
API call. A failed replacement preserves the last completed result.

The Python standard-library server serves an explicit static-file allowlist
and same-origin JSON routes. It binds to loopback only. The browser never gets
API credentials, raw provider responses or tuning controls. Session cookies,
CSRF tokens, host/origin checks, bounded request/session data and a single
active search protect this local bridge. The 32 in-memory browser sessions
retain the latest result while the server runs; this is presentation state,
separate from the unchanged complete-result cache.

This is the connected local application. Internet hosting, authentication and
multi-user deployment are still a separate step; it has not been published.

## Preserved Streamlit version

`TREC-COVID/app.py` remains unchanged and runs with its existing command on
port 8503. A byte-for-byte snapshot of the current interface, assets and docs is
also in `TREC-COVID/results/custom_html_frontend_v1/streamlit_saved/`.
No rollback is needed to use Streamlit. The research interface, SciFact and
country-search project are untouched.

## Design and asset provenance

This surface inherits the palette, serif/sans division and flat paper list from
`TREC-COVID/DESIGN.md`. The approved custom mockup supplies compact fields and
the responsive abstract reader. The original Streamlit design document is
preserved. Fonts use the existing local files and license in `assets/fonts/`.
The nine local Lucide icons are pinned to 0.468.0; their source and license are
in `public/ICONS-SOURCE.json` and `public/ICONS-LICENSE.txt`. No runtime CDN is used.

## Desktop search layout

At widths of 821 CSS pixels and above, the landing page follows the approved
two-column preview: a bounded 1200px main region, .9 / 1.1 column proportions,
a 56px gap, at least 64px top spacing and three example questions. Desktop
vertical spacing adapts to the browser height, with the footer at the bottom
when content fits and in normal flow when it needs more room. The existing
phone/tablet layout and all results layouts remain
unchanged. Examples fill the question field; Search still starts retrieval.

The previous custom interface is saved byte for byte in
`TREC-COVID/results/desktop_two_column_v1/previous/web/` (public files and this
README). Restoring those files restores the prior interface without changing
the search service. Layout measurements, screenshots and verification evidence
are saved beside that backup. The Streamlit interface is also still available.
The subsequent desktop bottom-spacing adjustment has its own pre-change backup
and verification in `TREC-COVID/results/desktop_bottom_spacing_v1/`.

## Verification

```sh
SciFact/.venv/bin/python -m unittest discover -s TREC-COVID/web -p test_web.py -v
node --check TREC-COVID/web/public/app.js
```

Tests cover the fixed engine call, exact record/rank/score preservation across
all 50 saved official rankings, cache/fallback display fields, safe failure,
search concurrency, feedback provenance, session isolation and HTTP boundaries.
They use a fake engine and temporary feedback database, without paid calls.
Live verification and screenshots are in `results/custom_html_frontend_v1/`.
