# Ettin options added to TREC-COVID Streamlit

The running app at http://127.0.0.1:8503 now includes **Ettin-32M** and **Ettin-32M + BM25 fusion (75% / 25%)**. Original TF-IDF remains the initial selection, and all previous search choices and comparisons remain available.

Both new routes use the evaluated newer title/abstract BM25 top 100 and PostgreSQL paper records. Ettin runs in its existing isolated environment using the pinned model, MPS, float32, SDPA, batch 8 and 512-token input limit. They share one warmed model while Streamlit runs. Selecting another Ettin option reuses readiness; a stopped worker triggers preparation again. Query answers are not served from the offline evaluation files.

Compare versions shows Ettin alone and 75/25 fusion side by side using one shared Ettin scoring pass. Normal search computes only its selected output. All 100 candidates are reranked even when 5, 10 or 20 are displayed. Paper movement captions identify BM25 as the source ranking; score labels distinguish Ettin logits and weighted RRF scores. Existing backend switches are disabled for these two fixed evaluated routes, with an explanation shown in the UI.

The previous app, README, legacy test and relevant engine files are copied to `results/interface_before_ettin/` with hashes. Existing engine/model source files, saved rankings, indexes, pilot artifacts and SciFact source remain unchanged. No model was retrained and no previous version removed.

Validation: two new integration tests passed, checking shared warm-up, worker restart, saved ranking IDs/order/scores, both modes, result counts, new/empty/unknown queries, and return to the original default. The existing backend/comparison regression test passed, covering original/inverted implementations, normal/Compare separation, TinyBERT saved results and result counts. Verification includes the running server health endpoint. Native browser verification is recorded separately after the final live check.

The local TREC-COVID server was restarted on its existing port so the updated code is loaded. SciFact's server was left alone. The app still requires the project PostgreSQL service, the existing `.venv-ettin32` environment and pinned model files.

Evidence: `verification.json`, `tests.log`, `legacy-tests.log`, `protected_before.json` and the saved previous-interface manifest. The only pre-existing Python source changed for integration is `app.py`; the additive adapter is `streamlit_ettin_engine.py`. Backend evaluation code is reused unchanged.
