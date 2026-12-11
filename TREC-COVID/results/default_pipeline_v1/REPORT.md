# Finalized TREC-COVID default

New Streamlit sessions now select **BM25 + MiniLM + Haiku (top20)**. The option list and other methods remain available, including Original TF-IDF and the higher-quality/heavier Ettin/Nemotron reference. Compare remains off initially. This promotes the chosen quality–speed balance; it does not declare an independent final-quality benchmark or retrain a model.

The selected route retains PostgreSQL-built title/abstract BM25100 → MiniLM FP32/batch8/MPS100 → Haiku clearer prompt20. FP16, packed inputs and other experiments remain separate. Complete-result caching and usefulness feedback remain enabled; feedback is logging-only. No scoring, prompt, model, cache implementation, feedback behavior, budgets, retry or fallback settings changed.

Sixteen UI/storage/cache/replay checks passed. The default test now asserts the new initial selection, Compare off, the Original TF-IDF option still present, and no search/generation on startup. Legacy route tests explicitly select their baseline before running, rather than depending on the old default; that loader was checked separately.

A real AppTest startup prepared PostgreSQL and the FP32/batch8 MPS worker while inference/token-counter requests and reranking were blocked. No paid call or spending reservation occurred. Startup makes the existing free model-access metadata check and local warm-up only. App health was checked after restarting the server on port8503. Users must click Search to request a new search.

Protected search, model, client, cache, feedback and saved evaluation files passed SHA256 checks. Prior app and README are in `previous/`. The existing conservative result-cache code fingerprint can cause a one-time miss after this UI update; no stored payload or user feedback was rewritten or deleted. Subsequent caching rules remain unchanged.

Evidence: `configuration.json`, `startup_verification.json`, `protected_before.json`. Streamlit: http://127.0.0.1:8503.
