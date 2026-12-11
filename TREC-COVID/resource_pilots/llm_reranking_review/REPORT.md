# ENG-29: LLM reranking feasibility review

Checked 2026-11-26. Research only: no installation, model-weight download, provisioning, LLM inference or app changes.

## Task context

Linear ENG-29 (https://linear.app/hritika-joshi/issue/ENG-29/19-try-replacing-tinybert-with-an-llm) asks to try an LLM such as DeepSeek, compare search results and response time, and explore OpenRouter free models. No deadline was used to organize the experiment. Our proposed optional stage follows the stronger current Ettin-68M/BM25 fusion, rather than replacing TinyBERT inside the old hybrid engine. Include the saved TinyBERT system as an additional historical control and clearly distinguish different candidate pipelines.

## Local resources

Mac: 8 GiB unified RAM, 8 CPU cores, about 12 GiB filesystem space free; system-wide occupied swap about 3.51 GiB and memory_pressure reported 38% free at inspection. Occupied swap is not proof of current critical pressure. Ollama, llama-server and LM Studio CLI were not found on PATH (this does not prove no GUI app is installed).

A plausible small local backup is Qwen3-1.7B Q4_K_M through llama.cpp. Public ggml-org file metadata reports 1,282,439,264 bytes (1.28 GB decimal) for its single quantized weight file. This excludes tokenizer/runtime install or cache overhead. Loaded weights plus context/KV cache and runtime require more memory; no actual total RAM or latency was measured, and no assumption of good relevance ranking should be made from model size. It may fit an isolated pilot but is a weaker first choice on this busy8-GiB Mac than a hosted test. Do not install over the existing search environments.

Sources: https://huggingface.co/ggml-org/Qwen3-1.7B-GGUF/tree/main and https://huggingface.co/Qwen/Qwen3-1.7B

## Hosted candidates and recommendation

Recommend a pilot with fixed model google/gemma-4-31b-it:free. Its public catalog entry currently reports zero prompt/completion prices, 262,144-token context, JSON response_format and configurable reasoning. JSON-schema enforcement is not advertised for this endpoint, so validate every returned ID/order ourselves. This selection is a feasibility choice, not evidence that it will outperform Ettin.

A second possible candidate is nvidia/nemotron-3.5-super-vl:free: currently zero prompt/completion prices,1M context, structured outputs and configurable reasoning. Its free endpoint explicitly logs sessions for security/product improvement. Provider/data policies differ; send only public benchmark query/title/abstract text and no qrels. Do not assume hosted means zero retention.

The public catalog at inspection did not list a free DeepSeek entry. Do not assume old examples or a task suggestion imply current availability. Avoid openrouter/free for a controlled comparison because it can choose different models. Exact model/provider behavior can still change; record the serving metadata and date.

Sources: https://openrouter.ai/google/gemma-4-31b-it:free and https://openrouter.ai/nvidia/nemotron-3.5-super-vl:free and https://openrouter.ai/api/v1/models

## Cost, quota and speed

Chosen :free entries currently advertise $0 model token pricing. Free access still has account/provider quotas and capacity limits. Recheck price and account limits immediately before an authorized pilot; do not buy credits or silently fall back to paid models. Numeric limit values were not reliably exposed by the documentation renderer, so check the authenticated key metadata rather than inventing a quota.

No OpenRouter API key is set in the current process environment; no credential value was read or printed. This is not an exhaustive search of user credential storage. A key would need to be configured locally before a pilot. No API speed has been measured, and larger model quality or speed is not guaranteed. The Mac avoids model-weight memory/download costs, but internet latency and provider waits are added.

Sources: https://openrouter.ai/docs/api_reference/limits and https://openrouter.ai/docs/guides/privacy/provider-logging

## Concrete proposed pilot

Use queries1,12,25,38,50, the same preselected resource-pilot IDs. For each, take the current best saved fusion top20 and give one fixed instruction to rank only these papers for the original query using supplied title/abstract evidence. Return20 temporary IDs only, never an answer to the scientific question. Keep original ranks21–100 unchanged. Do not include qrels or evaluation scores in requests.

Those five actual top20 paper texts contain22,425–36,022 characters, roughly5,606–9,006 tokens at4 characters per token, plus query/instruction/ID overhead. This is a rough sizing estimate, not exact tokenization, and comfortably below the shortlisted API contexts. Preserve original text where possible; record any fixed truncation if required.

Make two predetermined input orders per query (10 initial requests total) to check position sensitivity, not select the higher scoring answer. Use fixed supported generation settings, disable extended thinking initially if supported, and record model/provider, prompt hash, usage, output validity and elapsed API time. Refuse duplicate/missing/unknown IDs. Record failures; do not quietly present original fallback ranks as successful LLM outputs. Evaluate only after outputs are frozen, compare saved controls, and label the five-query quality result exploratory.

Only the added API stage can be timed using saved candidates. A later authorized live integration would be required to measure complete search latency including current retrieval/reranking. No recommendation to replace the current best can be made until relevance and speed are measured.

Pilot details and public catalog snapshot are saved alongside this report. No existing versions were modified.
