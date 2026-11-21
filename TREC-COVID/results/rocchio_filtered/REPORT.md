# Filtered, weaker Rocchio: exploratory comparison

One configuration: frozen English stop words and single-letter fragments removed from feedback; beta 0.2 instead of 0.5. Original query, full corpus and first five feedback papers unchanged. No refit, deduplication, sweep or judgment-based feedback.

| Method | nDCG@10 | Recall@100 | MRR@10 | Mean retrieval ms |
|---|---:|---:|---:|---:|
| baseline | 0.399204 | 0.080437 | 0.573881 | 102.1 |
| rocchio | 0.388854 | 0.081407 | 0.513135 | 215.0 |
| filtered | 0.414498 | 0.084422 | 0.586381 | 208.7 |

## Paired differences: filtered minus reference

- Versus baseline, nDCG@10: +0.015294; query-bootstrap 95% interval [-0.00020578042298463823, 0.029971731913696745]; 25 wins / 14 ties / 11 losses.
- Versus baseline, Recall@100: +0.003985; query-bootstrap 95% interval [0.0018142390202703605, 0.006337392458905596]; 27 wins / 13 ties / 10 losses.
- Versus baseline, MRR@10: +0.012500; query-bootstrap 95% interval [-0.021833333333333337, 0.04515119047619036]; 10 wins / 37 ties / 3 losses.
- Versus rocchio, nDCG@10: +0.025643; query-bootstrap 95% interval [0.007045629836021462, 0.045744485530659185]; 20 wins / 22 ties / 8 losses.
- Versus rocchio, Recall@100: +0.003015; query-bootstrap 95% interval [-0.000281254621876596, 0.006324977591437697]; 24 wins / 8 ties / 18 losses.
- Versus rocchio, MRR@10: +0.073246; query-bootstrap 95% interval [0.033166666666666664, 0.12194583333333332]; 14 wins / 35 ties / 1 losses.

## Actual examples

Query 33: What vaccine candidates are being tested for Covid-19?

Added: role, important, treatments, pandemic, investigated.

- baseline: nDCG@10 0.272670; first judged-relevant rank 7; Developing a vaccine for covid-19..
- rocchio: nDCG@10 0.000000; first judged-relevant rank 31; Covid-19: What do we know so far about a vaccine?.
- filtered: nDCG@10 0.287448; first judged-relevant rank 6; Developing a vaccine for covid-19..

Query 43: How has the COVID-19 pandemic impacted violence in society, including violent crimes?

Added: family, increased, risk, restrictions, women, work, events, evd, zones, outbreak, zone, transmission, drc, recent, estimated, democratic, congo, health, republic, 2019.

- baseline: nDCG@10 0.850189; first judged-relevant rank 1; Increased Risk for Family Violence During the COVID-19 Pandemic.
- rocchio: nDCG@10 1.000000; first judged-relevant rank 1; Increased Risk for Family Violence During the COVID-19 Pandemic.
- filtered: nDCG@10 0.952606; first judged-relevant rank 1; Increased Risk for Family Violence During the COVID-19 Pandemic.

Query 8: how has lack of testing availability led to underreporting of true incidence of Covid-19?

Added: rheumatic, tuberculosis, japan, diseases, pandemic, patients.

- baseline: nDCG@10 0.311869; first judged-relevant rank 6; Testing for COVID-19.
- rocchio: nDCG@10 0.055023; first judged-relevant rank 3; Testing for COVID-19.
- filtered: nDCG@10 0.118644; first judged-relevant rank 3; Testing for COVID-19.

Query 50: what is known about an mRNA vaccine for the SARS-CoV-2 virus?

Added: 1273, inactivated, preclinical, lipids, coagulation, know, vaccines, focus, data, prefusion, development, spike, phase, began, based, noses, lnp, trial, production, immunogen.

- baseline: nDCG@10 0.424926; first judged-relevant rank 1; Preclinical data from SARS-CoV-2 mRNA vaccine.
- rocchio: nDCG@10 0.491180; first judged-relevant rank 1; Preclinical data from SARS-CoV-2 mRNA vaccine.
- filtered: nDCG@10 0.565748; first judged-relevant rank 1; Preclinical data from SARS-CoV-2 mRNA vaccine.

## Interpretation and limits

Compare the primary metric nDCG@10 and tradeoffs in recall, MRR and latency; higher cosine scores do not prove relevance. The discussed vaccine and violence queries plus post-hoc extreme cases illustrate behavior, not a representative sample.

These are reused, previously inspected queries. Intervals use 5000 paired query-bootstrap draws (seed 20261116), are exploratory and unadjusted for repeated experiments. All 50 queries form one shared-paper connected group, so a meaningful cluster bootstrap is unavailable. Gains need independent confirmation. Two changes were combined; their individual effects were not isolated. Unjudged papers are not known irrelevant.

All three methods ran on the same loaded index with rotating order. Latency includes retrieval and query expansion but excludes loading, assessment and file writes. Original models, saved runs and UI/defaults remain unchanged. `model_spec.json` plus `stop_words.json` reproduce this variant without duplicating the index.

Reproduce a search: `SciFact/.venv/bin/python TREC-COVID/rocchio_filtered.py --query "What vaccine candidates are being tested for Covid-19?" --top-k 10`.
