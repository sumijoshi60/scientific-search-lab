# Five weak queries in the early unique-papers default

This review uses the preserved original-50 TREC-COVID rankings, actual candidate
titles/abstracts, the actual first Haiku request and response, and the frozen
corpus. No retrieval or model scoring was rerun. No paid API calls, new relevance
judgments, application changes or search-setting changes were made.

## Selection and interpretation

Among the 50 queries, 29 had no unresolved publication grade in their final top
10. We selected the five lowest publication nDCG@10 scores in that group:
21, 50, 11, 31 and 1. This selection makes the displayed-result errors clear
without resolving uncertain labels in our favor.

Each verified publication is counted once. A grade of 2, 1 or 0 below comes
from agreeing supplied judgments across its verified aliases. Conflicting
alias grades and wholly unjudged groups remain unknown throughout this review.
No judgments are replaced based on our reading of an abstract. Missing a paper
from the top 10 is distinct from removing it from the saved top 100.

## Where the useful papers became less visible

| Query | Final nDCG@10 | Known grade-2 papers in candidate 100 | In MiniLM's top 20 sent to Haiku | In final top 10 |
|---|---:|---:|---:|---:|
| 21: mortality rates | 0.4194 | 55 | 13 | 4 |
| 50: mRNA vaccines | 0.5383 | 7 | 3 | 3 |
| 11: triage guidelines | 0.6418 | 24 | 6 | 5 |
| 31: coronavirus versus seasonal flu | 0.6854 | 9 | 6 | 5 |
| 1: COVID-19 origins | 0.7220 | 23 | 5 | 3 |

The three columns use different cutoffs. A reduction alone is not proof of an
error: Haiku sees only 20 candidates and nDCG evaluates only 10. The examples
below show known lower-grade results ahead of higher-grade papers that were
available, or useful papers that never reached the later stage.

### 21 — Mortality rates: missing disease context and final ordering

Saved query: **what are the mortality rates overall and in specific populations**.
The query text supplied to both models does not say COVID-19. The official
narrative explicitly asks about COVID-19 fatality rates across countries and
population groups; that narrative was not part of the model input.

The saved 100 candidates contain 55 agreed grade-2 publications. Even after
MiniLM selected its top 20, Haiku received 13 grade-2 papers. Thus the final
shortlist already contained enough known high-grade results to fill a top 10.

- **COVID-19 death rates by age and sex and the resulting mortality vulnerability
  of countries and regions in the world** (`cysj93kv`, grade 2):
  BM25 rank **26 → MiniLM 3 → Haiku 12**. It was available to Haiku and was
  pushed below the evaluated top 10.
- A Beijing under-five mortality study covering 1992–2015 (`464cqc16`, grade 0)
  moved **BM25 5 → MiniLM 17 → Haiku 4**. Its abstract concerns historical
  childhood mortality, while the narrative's disease context is COVID-19.

MiniLM nDCG@10 was **0.6028**; final Haiku nDCG@10 was **0.4194**. Both are
exact for this query's top 10. The saved response mapping was checked: this
ordering came from Haiku, not a mismatch between opaque IDs and paper records.

**Diagnosis:** final ordering was a clear loss relative to supplied judgments.
Missing disease context is a plausible contributor, not a demonstrated causal
explanation. Some general mortality literature itself has supplied grade 2, so
a blanket filter against general or older papers would not be justified.

### 50 — mRNA vaccines: a candidate miss and loss of platform specificity

Saved query: **what is known about an mRNA vaccine for the SARS-CoV-2 virus?**

- The grade-2 **Phase 1/2 Study ... COVID-19 RNA Vaccine Candidate (BNT162b1) ...
  Interim Report** (`akbq0ogs`) is present in the corpus but absent from the saved
  100 unique candidates. Its frozen abstract explicitly describes an mRNA
  vaccine and human safety/immunogenicity data. Neither reranker received it.
- Within the selected 100, **Vaccines and Therapies in Development for SARS-CoV-2
  Infections** (`kf7yz3oz`, grade 2) went **BM25 66 → MiniLM 56 → final 56**;
  it never reached Haiku's top 20.
- **Designing a novel mRNA vaccine against SARS-CoV-2: An immunoinformatics
  approach** (`q77da2y3`, grade 2) went **BM25 3 → MiniLM 3 → Haiku 5**.
- Meanwhile **Development of an inactivated vaccine candidate for SARS-CoV-2**
  (`f5s0ntps`, grade 0) moved **BM25 19 → MiniLM 20 → Haiku 4**. Its title and
  abstract identify an inactivated-virus vaccine, a different platform from the
  requested mRNA vaccine.

MiniLM nDCG@10 was **0.5956–0.6651**, with one unresolved top-10 grade. Final
Haiku scored **0.5383**, below even that MiniLM lower bound. All three known
grade-2 papers in Haiku's input made the final top 10, but lower-grade ordering
and omitted grade-1 alternatives still reduced its score.

**Diagnosis:** there is both a candidate-selection gap and a final specificity
problem. The complete original BM25 top-1000 list was not saved, so we cannot
tell whether BNT162b1 missed that pool or the subsequent 100-publication cutoff.
Its abstract does contain the query's mRNA/SARS-CoV-2 terminology; this is not
proof of a complete vocabulary mismatch.

### 11 — Triage: useful protocols missed MiniLM's top-20 gate

Saved query: **what are the guidelines for triaging patients infected with coronavirus?**

- **A Double Triage and Telemedicine Protocol ... Emergency Department in Taiwan**
  (`j1b1hk8t`, grade 2) went **BM25 28 → MiniLM 35 → final 35**. The saved
  abstract describes a COVID-19 emergency-department triage protocol, but Haiku
  never received the paper.
- **Policies and Guidelines for COVID-19 Preparedness: Experiences from the
  University of Washington** (`v9zrivd3`, grade 2) went
  **BM25 53 → MiniLM 20 → Haiku 20**. Haiku saw it but kept it below the top 10.
- Cardiopulmonary-resuscitation guidelines (`0j3qaxg0`, grade 0) moved
  **BM25 39 → MiniLM 12 → Haiku 3**. Their abstract concerns resuscitative
  management, while the official narrative seeks patient-prioritization guidance.

There were 24 known grade-2 papers in the 100 candidates, but only six reached
Haiku's top 20. Nevertheless Haiku improved nDCG@10 from MiniLM's
**0.4061–0.4755** to **0.6418**.

**Diagnosis:** MiniLM's selection gate and distinctions between different kinds
of clinical guidelines are useful targets. Haiku helped overall on this query;
the remaining errors do not support removing it.

### 31 — Coronavirus versus flu: comparisons were confused with seasonality

Saved query: **How does the coronavirus differ from seasonal flu?**

- **Relative disease burdens of COVID-19 and seasonal influenza in New York City**
  (`wtqwghon`, grade 2) went **BM25 22 → MiniLM 46 → final 46**. Its abstract
  explicitly compares COVID-19 and influenza mortality burdens, but it never
  reached Haiku.
- **Comparative review of respiratory diseases caused by coronaviruses and
  influenza A viruses during epidemic season** (`gc3iq0wp`, grade 2) went
  **BM25 83 → MiniLM 18 → Haiku 14**. It reached Haiku but stayed below the top 10.
- **Does COVID-19 infection impact on the trend of seasonal influenza infection?**
  (`l11puhp4`, grade 0) went **BM25 14 → MiniLM 1 → Haiku 7**. Its abstract
  studies changes in influenza incidence during COVID-19 rather than directly
  comparing the two diseases as requested in the official narrative.

MiniLM passed six of the nine candidate grade-2 papers to Haiku. Haiku improved
nDCG@10 from **0.4471–0.5419** to **0.6854**, while several prominent results
still emphasized seasonality or related questions.

**Diagnosis:** preserving the comparison relationship matters at both reranking
stages. This is more specific than matching both disease names or the word
“seasonal.”

### 1 — Origins: focused studies stayed behind broader reviews

Saved query: **what is the origin of COVID-19**.

- **Origin and cross-species transmission of bat coronaviruses in China**
  (`8arwlhf0`, grade 2) went **BM25 31 → MiniLM 38 → final 38**.
- **A novel bat coronavirus reveals ... a possible recombinant origin of HCoV-19**
  (`dbowa5bt`, grade 2) went **BM25 24 → MiniLM 58 → final 58**.
  Both were retrieved, but neither was passed to Haiku.
- A genomic-origin/phylogenetic study (`zdv0ilti`, grade 2) went
  **BM25 56 → MiniLM 18 → Haiku 13**. It moved upward under Haiku but still did
  not make the top 10.
- The broader **Origin, Potential Therapeutic Targets and Treatment for
  Coronavirus Disease (COVID-19)** (`1c47w4q5`, grade 1) moved
  **BM25 11 → MiniLM 10 → Haiku 4**.

Of 23 known grade-2 candidates, five reached Haiku and three reached the final
top 10. MiniLM nDCG@10 was **0.6250–0.7835**; Haiku was **0.7220**. The
unresolved MiniLM grades prevent declaring an overall stage winner here. The
final top 10 has no grade-0 papers: its weakness is seven grade-1 papers occupying
positions that could potentially hold higher-graded papers.

**Diagnosis:** MiniLM's top-20 gate misses focused origin-related studies;
Haiku also leaves some known higher-grade material below the display cutoff.
These are retrieval-relevance observations, not verification of the scientific
claims made in the archived papers.

## Did choosing the wrong duplicate copy explain these cases?

All 500 retained candidate records were compared with the frozen corpus text
and their verified publication aliases. There was one retained record with an
empty abstract; its verified identity had no alternative nonempty abstract, and
it was at rank 48, outside Haiku's input. There were **zero** cases of retaining
an empty abstract while a verified alias supplied a nonempty one.

Fifteen query–candidate cases had a somewhat longer alias abstract; the largest
increase was 19 words. Length alone does not establish better evidence or a
better neural score. This review supplies no demonstrated empty-copy replacement
bug to fix. Similar-looking titles in different verified identity groups were
not merged or relabeled.

## What to test next, without changing the current default

The clearest first experiment would be a separate, small Haiku prompt/context
pilot that makes the dataset's COVID-19 context and the query's explicit scope
constraints harder to lose: vaccine platform, comparison relationship and
triage versus other clinical procedures. Mortality and mRNA-vaccine results
show useful candidates already present in Haiku's input being ordered poorly.
This is a hypothesis to test, not a promised improvement.

MiniLM's top-20 selection is a second, separate investigation, particularly for
triage, direct disease comparisons and focused origin studies. A Haiku-only
change cannot recover a paper it never receives. The BNT162b1 candidate miss
also warrants a separate BM25 pool/cutoff investigation if authorized.

No proposed prompt, query transformation, candidate depth, model, grouping map,
default or other search setting has been changed. These five previously used
queries are diagnostic development cases, not independent test evidence.

## Evidence files

- `protocol.json`: fixed selection and review scope with input hashes.
- `evidence.json`: all five 100-candidate stage traces, grades, representative
  audits and known relevant groups outside the saved candidate set.
- `corpus_evidence.json`: matching frozen-corpus records used for this review.
- `verification.json` and `review_checks.json`: preservation, source and response
  mapping checks. No external services or credentials are used.
