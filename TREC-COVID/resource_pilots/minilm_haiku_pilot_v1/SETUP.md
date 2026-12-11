# Claude key setup and MiniLM + Haiku pilot

Key setup helper: `TREC-COVID/claude_credentials.py`. It accepts hidden Terminal input, makes only a read-only authenticated model lookup at api.anthropic.com, and saves a verified key in `.env.claude` with permissions600. The file is already covered by Git ignore rules. Three offline key-handling tests passed. No Claude key is configured yet and no paid generation has occurred.

Create a key in your existing account at https://platform.claude.com/settings/keys and run the helper from your own Terminal. Do not put a secret in chat or a shell command argument. The helper refuses an existing file or symlink and never prints the key. It verifies access to claude-haiku-5-5; if that fails, do not silently switch to another model.

The proposed pilot uses original queries1,12,25,38,50. BM25 retrieves100, the existing MiniLM reorders them, and Haiku reorders its top20. Keep validation, one corrective retry and whole-query MiniLM fallback. Maximum10 generation requests and a$0.10 application budget, enforced before requests when the pilot runner is prepared. This setup helper does not itself run the pilot or enforce account-wide spending limits.

Compare quality with MiniLM alone and the saved current-best and Nemotron cascades on exactly the same five topics. Record full request latency and cost, including retries/fallbacks. Existing comparator timings are historical unless remeasured; changing both the reranker and LLM is a system comparison. No full50 run or app promotion is authorized by this pilot setup.

Current public model/pricing references: https://platform.claude.com/docs/en/about-claude/models/overview and https://platform.claude.com/docs/en/about-claude/pricing . Account/model access and prices must be checked again before paid generation.
