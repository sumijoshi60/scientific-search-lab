# Identical-input Haiku ranking consistency

The pilot confirmed that final rankings can change without any change to the query, papers, paper order, prompt or model settings. Variation was topic-dependent: the origin topic retained its nDCG value, biomarkers changed a little, and the mRNA-vaccine topic changed more.

## Design

Three fixed topics (1,25,50), each repeated three times, round robin. These are fixed spread-of-topic selections from the earlier pilot, not chosen after seeing their stability. The100 saved MiniLM-ranked papers were held constant; their top20 identities/order match the current batch8 pipeline. The current live client's exact request construction, clearer prompt, pinned Haiku model, output1024 limit, disabled thinking, token counter, validation, one corrective retry, connection reuse, access cache and budget reservations were preserved. No new temperature or seed setting was added. SHA256 hashes confirmed byte-identical initial generation bodies for all repeats of each query and matched the previously verified live requests.

This isolates Haiku reranking. BM25 and MiniLM were not repeatedly recomputed, so input variation from retrieval is excluded. Relevance judgments were used only in post-call evaluation, not model requests. No production code or Streamlit settings changed.

## Results

| Query | nDCG@10 run1 | Run2 | Run3 | Mean pairwise common top10 papers |
|---|---:|---:|---:|---:|
| 1: what is the origin of COVID-19 | 0.6795 | 0.6795 | 0.6795 | 10.00/10 |
| 25: which biomarkers predict the severe clinical course of 2019-nCOV infection? | 0.9526 | 0.9653 | 0.9608 | 9.33/10 |
| 50: what is known about an mRNA vaccine for the SARS-CoV-2 virus? | 0.5590 | 0.5908 | 0.6255 | 7.33/10 |

Across the three-topic averages, nDCG@10 was0.73035,0.74518 and0.75526 for rounds1,2 and3. This sequence should not be interpreted as learning or improvement over time: the model settings and input did not change, and three draws are too few to establish a trend.

The first supplied-judgment relevant paper was at rank1 in every run. MRR@10 therefore stayed1.0. Recall@100 also stayed unchanged (three-topic macro0.097026), since the same100 candidates were preserved. These values are for this three-query sample, not the existing full50 benchmark.

- Origin: the same10 papers stayed in the top10, with two distinct top10 orders and three distinct full100 orders. The relevance-grade sequence at ranks1–10 was identical in all three origin-query runs. Thus paper identity/order can change without changing nDCG.
- Biomarkers: three distinct top10 orders; each pair shared9 or10 papers. Largest observed nDCG spread was0.01268.
- mRNA vaccines: three distinct top10 sets and orders; each pair shared7 or8 papers. Largest observed nDCG spread was0.06653. Top10 overlap measures membership, not whether papers occupy the same positions.

## Real example: the mRNA-vaccine topic

Run1 had nDCG0.55897; run3 had0.62549. The first seven ranks were unchanged, but three papers entered/exited ranks8–10. The paper **“From SARS-CoV to SARS-CoV-2: safety and broad-spectrum are important for coronavirus vaccine development”** (`8zzi6gu9`, supplied relevance grade1) moved from rank11 to rank8. Another grade1 paper (`rl2qxd03`) moved13 →10. Their relevance now contributes within the nDCG@10 cutoff, replacing grade0 papers. This explains the higher score even though the first relevant paper remained at rank1.

| Paper ID | Title | Supplied grade | Run1 rank | Run3 rank |
|---|---|---:|---:|---:|
| t1xjy12y | Genome based Evolutionary study of SARS-CoV-2 towards the Prediction of Epitope Based Chimeric Vaccine | 0 | 8 | 13 |
| 5bftuzw5 | Development of an inactivated vaccine candidate for SARS-CoV-2 | 0 | 9 | 11 |
| f5s0ntps | Development of an inactivated vaccine candidate for SARS-CoV-2 | 0 | 10 | 12 |
| 8zzi6gu9 | From SARS-CoV to SARS-CoV-2: safety and broad-spectrum are important for coronavirus vaccine development | 1 | 11 | 8 |
| 7jsponjx | The SARS-CoV-2 Vaccine Pipeline: an Overview | 0 | 12 | 9 |
| rl2qxd03 | The SARS-CoV-2 Vaccine Pipeline: an Overview | 1 | 13 | 10 |

Grades0,1,2 here are the supplied judgments; equal titles do not imply equal paper IDs or judgments. We do not infer relevance from titles. The full ranking and per-ID grades are saved in `vaccine_example.json`.

## Reliability, cost and limits

All9 requests completed on their first attempt: zero invalid outputs, retries or fallbacks. Preparation made no paid calls. Estimated usage cost was **$0.0106083**, approximately1.06 US cents, below the conservative$0.099216 reservation cap. Provider billing is authoritative. No costs were unknown. Mean Haiku-stage time including counter/validation was2.139 seconds; this is not complete-search latency.

This demonstrates within-pilot output variability with identical inputs. It does not identify which provider-side mechanism causes the differences, estimate a long-run variability distribution, or establish stability across all50 topics or new queries. It also does not show that the batch8 change caused any quality change: no batching change occurred between these repeated requests. Existing50-query evaluations remain saved. No mitigation, repeated-call voting, caching policy or new ranking strategy was deployed.

Evidence: `protocol.json`, `attempts.json`, `responses/`, `queries.json`, `scored_queries.json`, `summary.json`, `vaccine_example.json`, `verification.json`, `protected_before.json`. `check_haiku_consistency.py --summarize` recomputes analysis without further API calls; started paid runs are protected against duplicate execution.
