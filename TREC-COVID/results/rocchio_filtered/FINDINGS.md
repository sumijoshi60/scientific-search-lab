# Findings

The filtered/weaker variant has higher observed averages for all three relevance metrics than both original TF-IDF and original Rocchio on these 50 TREC-COVID queries. It remains about twice as slow as one-pass TF-IDF (208.7 vs 102.1 ms mean retrieval).

Against TF-IDF, nDCG@10 rises from 0.3992 to 0.4145 (+0.0153, about 3.8% relative); 25 queries improve, 14 tie and 11 regress. The exploratory paired-query bootstrap 95% interval for this difference is [-0.00021, 0.02997], including zero, so the observed gain does not establish a reliable improvement over TF-IDF. Against original Rocchio, the nDCG difference is +0.02564 with interval [0.00705, 0.04574].

The vaccine query recovers: first judged-relevant rank is 7 with TF-IDF, 31 with original Rocchio and 6 with filtered/weaker Rocchio. It now excludes feedback words such as 'is', 'our' and the fragment 's', but still adds 'role', 'important', 'treatments', 'pandemic' and 'investigated'. Filtering common words does not guarantee topic-specific terms; reducing feedback strength limits their influence.

The violence query remains better than TF-IDF on nDCG (0.9526 vs 0.8502), but loses some of original Rocchio's gain (1.0000). Testing-availability query 8 still regresses versus TF-IDF (0.1186 vs 0.3119), even though it improves over original Rocchio (0.0550). Its expansion includes unrelated terms such as 'rheumatic' and 'tuberculosis'. The variant reduces some drift; it does not solve it.

These are exploratory comparisons on previously examined queries. Query dependence and repeated experimentation limit confidence in the intervals. The stop-word filter and feedback weight changed together, so their individual effects are not isolated. Six targeted checks passed, all 50 filtered searches reproduced after reload, both control rankings matched their frozen versions, and 215 protected files remained unchanged. See REPORT.md, comparison.json, examples.json and per-query TSV files for details.
