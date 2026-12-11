# Single-call Nemotron Streamlit option

Added **Ettin-68M + BM25 + Nemotron (free)**. Original TF-IDF remains the initial default and all previous choices remain available. Prior app and README are saved alongside this report. The additive adapter inherits the preserved68M/32M/legacy engines.

## Behavior

Use the existing PostgreSQL-backed newer BM25 and Ettin-68M worker, then75% Ettin/25% BM25 rank fusion. Give only its top20 original titles/abstracts and the current query to the fixed free Nemotron endpoint. Keep positions21–100 unchanged. Both Nemotron and the standalone68M fusion reuse the existing warm base worker. Preparation never makes API calls. Compare shows base fusion and Nemotron from the same single base search and one API request, with a second request only for an invalid output.

The client checks the exact model's zero prompt/completion/request/reasoning pricing and schema support on each submitted search, verifies two free requests are available to reserve the possible retry, and sends provider maximum token prices0 with provider fallback disabled. No credits purchase, paid model or alternate model is selected. API key is loaded privately from the existing ignored local configuration, never shown in the UI or saved results.

Structured JSON and independent permutation validation enforce all20 IDs exactly once. One corrective retry is permitted. Persistent invalid output uses the complete original ranking. Missing key, insufficient quota, unavailable endpoint or transport errors also produce original-ranked results with an explicit fallback notice. No matching or fewer than20 candidates skip the API.

Successful Nemotron results have an order, not a relevance logit, RRF score or correctness percentage. The renderer labels this explicitly and shows movements from Ettin-68M/BM25 rank. Fallback retains original RRF scores. Both Compare columns are labeled honestly if fallback occurs. The UI explains that query/paper text is sent to OpenRouter.

## Verification

Nine offline tests passed (new client/UI checks plus existing consensus validators), including recorded-ranking UI replay at5/10/20 results, a recovered invalid output, exhausted retry, quota/price checks, unavailable service, correct score labels, whole-query fallback and one shared base search during Compare. The existing real32M/baseline UI regression passed. These replay tests do not claim a fresh generative model will reproduce every saved ranking.

A separate real Streamlit AppTest submitted the Canada query with Compare and20 results. The base column exactly matched saved evaluation IDs/scores; Nemotron used one actual free API call, applied a valid top20 permutation, and reported cost0. Details and observed IDs are in live_verification.json. No50-query rerun was performed. The server was restarted on http://127.0.0.1:8503 and its page/health returned200.

## Evaluation boundary

The evaluated model/prompt/temperature/seed/token limit/candidate pipeline and validation/retry/fallback choices are preserved. Arbitrary live queries do not have dataset IDs: their opaque-label permutation is seeded from a hash of query text instead of the evaluation's numeric queryID. This can affect generative output; no claim that the benchmark0.8902 is an exact re-evaluation of this live labeling rule is made. Provider behavior and input-order sensitivity can also change results. Saved evaluation records remain unchanged; no benchmark-specific query lookup or label-based choice is present.

Only app.py and README.md changed among the protected existing files. Existing adapters, models, indexes, SciFact source and all full-evaluation files remain intact. Local key permissions and absence of the credential from output artifacts were checked. source_manifest.json and verification.json record the final checks.
