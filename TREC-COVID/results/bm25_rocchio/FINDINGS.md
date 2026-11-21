# Findings: BM25 with Rocchio-style feedback

This single configuration improves the observed averages over BM25 on all 50 previously inspected TREC-COVID queries. nDCG@10 increases from 0.575544 to 0.608306 (+0.032762, about 5.7% relative), Recall@100 from 0.093714 to 0.109291, and MRR@10 from 0.758000 to 0.765389. It has the highest observed averages among the variants tried so far.

The nDCG comparison has 28 wins, 6 ties and 16 regressions. The paired-query bootstrap 95% interval for its mean difference is [0.010856, 0.055947]. The MRR interval includes zero, so the small MRR gain is uncertain. All intervals are exploratory, unadjusted for repeated experiments and limited by shared-query dependence; this is not a new held-out confirmation.

For hypertension complications (query23), added terms include risk, prognosis, inhibitors and ACE2; nDCG rises from 0.718827 to 0.966873. The top ten change from six grade2 papers plus one grade1 paper to nine grade2 papers plus one grade1 paper (three original results were unjudged, not confirmed irrelevant).

There are failures. For the vitamin-D query42, nDCG falls from 0.881356 to 0.675870. Words such as deficiency and supplementation move some general vitamin-D papers into the top ten even though they have grade0 for this query. A grade1 feedback paper rises above the previous grade2 leader. The vaccine query33 also slips from 0.540289 to 0.507162.

This is BM25 with Rocchio-style positive feedback, not cosine Rocchio directly applied to BM25. BM25 selects the top5 feedback papers; original normalized TF-IDF vectors supply the centroid. Common words/single-letter fragments are filtered. Up to20 new terms and retained original features receive feedback weights summing to20% of the original query token count. Final scoring adds fractional-weight single-term BM25 contributions to the unchanged original BM25 query score. The settings were frozen before the run; no sweep or corpus refit was performed.

The cost is higher retrieval time: stage-summed mean 2734.6ms versus 632.4ms for fresh BM25, about4.3 times as long. These times exclude model loads, file writes and evaluation. Separate stages avoid holding both large indexes simultaneously, so this is an indicative cost comparison rather than interleaved latency benchmarking. Peak per-worker RSS stayed below2.5GiB.

Three targeted tests passed. Fresh BM25 reproduced all historical rankings, all50 expanded rankings replayed after reload, the TF-IDF matrix stayed unchanged, and 240 protected files plus all experiment source hashes were reverified. Existing Streamlit options, models and evaluation results were preserved. See REPORT.md, examples.json, protocol.json, comparison.json and the per-query files for details.
