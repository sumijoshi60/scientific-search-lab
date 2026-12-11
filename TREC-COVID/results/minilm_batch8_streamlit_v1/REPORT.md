# Streamlit MiniLM batch8

Streamlit's BM25 → MiniLM → Haiku top20 route now requests MiniLM batch size8. No model, candidate count, token limit, prompt, retry, validation, spending limit or transport setting changed. The previous worker, search wrapper, Streamlit engine and README are in `previous/`.

The MiniLM worker accepts an explicit batch-size parameter. `QualitySearch()` and `MiniLM()` still default to16, preserving existing experiment defaults. Only Streamlit opts into8. Worker revisions include batch size so an existing worker is not silently reused with a different configuration.

Verification passed19 existing UI/client/policy tests. A separate run through the actual Streamlit search engine loaded the real PostgreSQL data and MPS MiniLM worker; worker statistics confirmed batch8. Queries1,12 and50 matched every saved100-paper MiniLM ranking, with maximum score difference0.0000019073486328125. Recorded Haiku replies replayed successfully through normal and Compare paths. This made no API calls and is not a new live Haiku quality or full-latency evaluation.

Model files and all protected prompt/client/ranking/evaluation files remained unchanged. The prior all50 and counterbalanced measurements in `../minilm_batch_sizes_v1/` found approximately4–5% faster MiniLM execution (about0.1 seconds), unchanged rankings and tiny score differences. No new claim about complete live search latency is made here.

Evidence: `verification.json`, `protected_before.json`. TREC-COVID Streamlit was restarted on port8503 to load the change.
