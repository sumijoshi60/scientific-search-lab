# Five-query MiniLM + Haiku pilot

Five reused exploratory topics; historical Nemotron timing, all other timings fresh. Includes free token counting, excludes preparation and browser rendering. Different cascades, not an isolated LLM comparison. Cost estimated from reported tokens and frozen official prices, not an invoice.

| Version | nDCG@10 | Recall@100 | MRR@10 | Mean complete seconds |
|---|---:|---:|---:|---:|
| MiniLM | 0.6580 | 0.0798 | 0.8500 | 2.215 |
| MiniLM + Haiku | 0.7479 | 0.0798 | 1.0000 | 4.762 |
| Ettin-68M / BM25 | 0.6915 | 0.0798 | 0.7500 | 5.983 |
| Ettin fusion + Nemotron | 0.7720 | 0.0798 | 1.0000 | 6.715 |

Haiku usage: 55107 input / 350 output tokens; estimated total $0.0056857. 5 paid generations, 0 corrective retries, 0 fallbacks. Application cap $0.10.

Free token-counter mean latency: 0.374s. MiniLM preparation/warmup: 14.567s, excluded from request timings.

Haiku only reorders MiniLM’s top20; ranks21–100 stay unchanged. All methods share the same100 candidate papers, so Recall@100 cannot improve. Unjudged papers receive zero evaluation credit; this is not proof of scientific irrelevance.

Existing versions and Streamlit remain unchanged. No full50 run or model promotion is authorized by this pilot.

Cost source: https://platform.claude.com/docs/en/about-claude/pricing — Haiku5.5 input $0.10/M, output $0.50/M, no prompt caching. Console billing is authoritative.

## Query 1: what is the origin of COVID-19

nDCG@10 MiniLM 0.6572 → Haiku 0.6795

- Rank 3 → 2; judgment 2: COVID-19 infection: Origin, transmission, and characteristics of human coronaviruses (1mjaycee)
- Rank 12 → 3; judgment 1: Origin, Potential Therapeutic Targets and Treatment for Coronavirus Disease (COVID-19) (1c47w4q5)
- Rank 9 → 5; judgment 1: Origin, transmission, diagnosis and management of coronavirus disease 2019 (COVID-19) (3ll2tlzr)
- Rank 10 → 6; judgment 1: Origin, transmission, diagnosis and management of coronavirus disease 2019 (COVID-19). (e6h1qvdk)
- Rank 17 → 7; judgment 1: Novel SARS-CoV-2/COVID-19: Origin, pathogenesis, genes and genetic variations, immune responses and phylogenetic analysis (6k5ac3f2)
- Rank 11 → 8; judgment 1: [What is the origin of SARS-CoV-2?] (dv9m19yk)

## Query 12: what are best practices in hospitals and at home in maintaining quarantine?

nDCG@10 MiniLM 0.2068 → Haiku 0.4739

- Rank 15 → 1; judgment 1: Achieving Safe, Effective, and Compassionate Quarantine or Isolation of Older Adults With Dementia in Nursing Homes (iphuh7wp)
- Rank 16 → 2; judgment 2: Achieving Safe, Effective and Compassionate Quarantine or Isolation of Older Adults with Dementia in Nursing Homes. (q03884i9)
- Rank 8 → 3; judgment 2: Addressing the Gaps in Preparation for Quarantine (hdbbgee2)
- Rank 6 → 4; judgment 0: 2018 AAHA Infection Control, Prevention, and Biosecurity Guidelines. (8z3l5k4l)
- Rank 12 → 6; judgment 1: The psychological impact of quarantine and how to reduce it: rapid review of the evidence (nyan7jnt)
- Rank 13 → 7; judgment 0: Hospital affiliated long term care facility COVID-19 containment strategy by using prevalence testing and infection control best practices (bmnq9b41)

## Query 25: which biomarkers predict the severe clinical course of 2019-nCOV infection?

nDCG@10 MiniLM 0.8303 → Haiku 0.9633

- Rank 9 → 8; judgment 2: Prediction of the severity of Corona Virus Disease 2019 and its adverse clinical outcomes. (dmbc8kb4)
- Rank 12 → 9; judgment 2: Prediction of the severity of Corona Virus Disease 2019 and its adverse clinical outcomes (2bjn0fmr)
- Rank 13 → 10; judgment 2: Hematologic, biochemical and immune biomarker abnormalities associated with severe illness and mortality in coronavirus disease 2019 (COVID-19): a meta-analysis. (fg69m7o0)

## Query 38: What is the mechanism of inflammatory response and pathogenesis of COVID-19 cases?

nDCG@10 MiniLM 1.0000 → Haiku 1.0000

- Rank 3 → 1; judgment 2: A Dynamic Immune Response Shapes COVID-19 Progression (xm0n9iu4)
- Rank 4 → 2; judgment 2: A dynamic immune response shapes COVID-19 progression (uxehz43v)
- Rank 8 → 3; judgment 2: COVID-19: a collision of complement, coagulation and inflammatory pathways (oj0zthe9)
- Rank 12 → 4; judgment 2: COVID‐19: a collision of complement, coagulation and inflammatory pathways (gkjb1y83)
- Rank 7 → 6; judgment 2: The pathogenesis and treatment of the `Cytokine Storm' in COVID-19 (fqlv35vo)
- Rank 13 → 7; judgment 2: Pathogenesis of COVID-19 from the Perspective of the Damage-Response Framework (ciej6zq9)

## Query 50: what is known about an mRNA vaccine for the SARS-CoV-2 virus?

nDCG@10 MiniLM 0.5956 → Haiku 0.6227

- Rank 2 → 1; judgment 2: SARS-CoV-2 mRNA Vaccine Development Enabled by Prototype Pathogen Preparedness (1v0f2dtx)
- Rank 1 → 2; judgment 2: An Evidence Based Perspective on mRNA-SARS-CoV-2 Vaccine Development (xbze5s3c)
- Rank 4 → 3; judgment 1: A single dose SARS-CoV-2 simulating particle vaccine induces potent neutralizing activities (ptvsie6m)
- Rank 3 → 4; judgment 2: Designing a novel mRNA vaccine against SARS-CoV-2: An immunoinformatics approach (q77da2y3)
- Rank 14 → 6; judgment 0: The SARS-CoV-2 Vaccine Pipeline: an Overview (7jsponjx)
- Rank 15 → 7; judgment 1: The SARS-CoV-2 Vaccine Pipeline: an Overview (rl2qxd03)
