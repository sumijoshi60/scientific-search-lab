# Gemma free-endpoint pilot attempt

The requested model google/gemma-4-31b-it:free returned HTTP429 on all3 bounded attempts. The captured upstream metadata identifies Google AI Studio shared-pool rate limiting. No valid model output or quality evaluation exists for Gemma. The run stopped without paid fallback.

A separate fixed-model Nemotron pilot was explicitly announced and saved under ../llm_nemotron_top20_v1/. It is not a Gemma result. The only change to this attempt's protected-file snapshot is the later authorized .gitignore addition for local Nemotron fixtures/payloads; existing application and model files remained unchanged.
