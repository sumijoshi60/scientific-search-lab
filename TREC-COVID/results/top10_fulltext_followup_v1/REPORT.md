# Targeted full-text follow-up of the five unknown top-10 results

Resolved **3 of the five** targeted question–paper pairs; **375 of 2,479 total pairs remain unknown** across 279 distinct corpus paper IDs.

All 2,101 previously non-null judgments and all other non-target judgment dictionaries are preserved exactly. Duplicate corpus IDs remain separate. The five records represent three publications. The guides and all saved rankings remain frozen; this is an AI-only evidence amendment with no human validation.

## Average results over all 50 questions

| Stage | Previous nDCG@10 bounds | Updated bounds | MRR@10 bounds | Saved mean latency |
|---|---:|---:|---:|---:|
| BM25 | 0.3686–0.4483 | 0.3686–0.4483 | 0.7144–0.7144 | 0.088 s |
| BM25 + MiniLM | 0.5473–0.6817 | 0.5487–0.6756 | 0.8720–0.8720 | 2.362 s |
| BM25 + MiniLM + Haiku | 0.6427–0.8077 | 0.6433–0.8077 | 0.9800–0.9800 | 4.041 s |

The ranges are exact missing-label completion bounds conditional on the pooled judgments, **not confidence intervals**. Unknowns outside the top 10 can still change the ideal ranking and nDCG denominator. These bounds do not account for AI-label errors or papers outside the judged pool.

Latency and cost are copied unchanged from the original evaluation. No search, model inference, paid API call, prompt change, application edit or secondary subset reselection occurred during recomputation.

## Targeted decisions

| Question | Corpus paper ID | New grade | Reason |
|---|---|---:|---|
| DRAFT-22 | 02890iye | Unknown | The exact publication is identified, but publisher access requires payment and no verified public full-text manuscript was found. |
| DRAFT-22 | 1ldgkkkb | Unknown | The exact publication is identified, but publisher access requires payment and no verified public full-text manuscript was found. |
| DRAFT-22 | rxr07ivt | 1 | The survey provides useful indirect evidence that labour epidural services remained available during the pandemic. It does not identify women with COVID or provide infection-specific safety, contraindication or feasibility findings for them. |
| DRAFT-25 | 72fu0keb | 0 | The article discusses general NHS waiting lists, elective activity and diagnostic capacity. It reports no heart-attack or cardiac-emergency attendance, care-access or delay evidence, and no separately identified non-COVID cardiac population. |
| DRAFT-25 | p0f5lrpb | 0 | The article discusses general NHS waiting lists, elective activity and diagnostic capacity. It reports no heart-attack or cardiac-emergency attendance, care-access or delay evidence, and no separately identified non-COVID cardiac population. |

Every new non-null grade has an exact source excerpt of at most 25 words and a unique located block. Identity/version-verified corpus/source bindings, immutable retrieval-record hashes and source bytes were checked. All 2,702 protected old files were checked unchanged before and after recomputation.

Artifacts: ai_relevance_judgments_v3.json/csv, ai_qrels_v3.tsv (graded pairs only), ungraded_v3.csv, comparison_v3.json, per_query_metrics_v3.json/csv, evidence_sources.json, targeted_patch.json and verification.json.
