# Three weak development results

Three illustrative weaknesses chosen after development evaluation: an absent top-100 match, acronym/word-form mismatch, and an outside-top-10 match. They are not a representative sample or a frequency estimate.

Same fitted index, tokenizer and scoring settings. Full positive-score ranks inspected only for these three development queries; saved rankings unchanged. Diagnostic score agreement checked to 1e-12.

Expected means listed in supplied BEIR judgments, not independently verified evidence or factual agreement. Unjudged returned papers are not relabeled irrelevant.

## Query 173: Specific entity names missing from the searchable text

Query: Bcp1 is a chaperone for Rpl23.

nDCG@10: 0.0000; Recall@100: 0.0000; reciprocal rank @10: 0.0000.

### Supplied expected papers

- 8126244: Rational Extension of the Ribosome Biogenesis Pathway Using Network-Guided Genetics (diagnostic rank 1303; saved top-100 rank None).

Biogenesis of ribosomes is an essential cellular process conserved across all eukaryotes and is known to require >170 genes for the assembly, modification, and trafficking of ribosome components through multiple cellular compartments. Despite intensive study, this pathway likely involves many additional genes. Here, we employ network-guided genetics-an approach for associating candidate genes with biological processes that capitalizes on recent advances in functional genomic and proteomic studies-to computationally identify additional ribosomal biogenesis genes. We experimentally evaluated >100 candidate yeast genes in a battery of assays, confirming involvement of at least 15 new genes, including previously uncharacterized genes (YDL063C, YIL091C, YOR287C, YOR006C/TSR3, YOL022C/TSR4). We associate the new genes with specific aspects of ribosomal subunit maturation, ribosomal particle association, and ribosomal subunit nuclear export, and we identify genes specifically required for the processing of 5S, 7S, 20S, 27S, and 35S rRNAs. These results reveal new connections between ribosome biogenesis and mRNA splicing and add >10% new genes-most with human orthologs-to the biogenesis pathway, significantly extending our understanding of a universally conserved eukaryotic process.

### First three returned papers

- Rank 1, 20524091: Chaperoning stem cells: a role for heat shock proteins in the modulation of stem cell self-renewal and differentiation? (unjudged).
- Rank 2, 13907427: DNA repair factor APLF is a histone chaperone. (unjudged).
- Rank 3, 37164306: Knockdown of the co-chaperone Hop promotes extranuclear accumulation of Stat3 in mouse embryonic stem cells. (unjudged).

### Explanation

The query's bcp1 and rpl23 tokens are absent from the fitted vocabulary. The listed paper also lacks chaperone in its title/abstract; only a, is and for contribute to its score. The first result scores strongly on chaperone but does not identify the requested entities.

This is a limitation of matching the supplied titles/abstracts. A listed relevant paper need not state the specific claim in its abstract. This observation does not establish that the qrel is wrong or that another algorithm would recover the missing evidence.

Possible later investigation (not implemented): After discussing improvements, investigate entity-aware retrieval or additional source text. Stemming alone cannot invent absent entity names.

The companion weak_results.json contains full returned abstracts and token-level score contributions.

## Query 955: Acronym and word-form mismatch

Query: Pioneer factor OCT3/4 interacts with major chromatin remodeling factors.

nDCG@10: 0.0000; Recall@100: 0.5000; reciprocal rank @10: 0.0000.

### Supplied expected papers

- 2078658: Oct4 links multiple epigenetic pathways to the pluripotency network (diagnostic rank 162; saved top-100 rank None).

Oct4 is a well-known transcription factor that plays fundamental roles in stem cell self-renewal, pluripotency, and somatic cell reprogramming. However, limited information is available on Oct4-associated protein complexes and their intrinsic protein-protein interactions that dictate Oct4's critical regulatory activities. Here we employed an improved affinity purification approach combined with mass spectrometry to purify Oct4 protein complexes in mouse embryonic stem cells (mESCs), and discovered many novel Oct4 partners important for self-renewal and pluripotency of mESCs. Notably, we found that Oct4 is associated with multiple chromatin-modifying complexes with documented as well as newly proved functional significance in stem cell maintenance and somatic cell reprogramming. Our study establishes a solid biochemical basis for genetic and epigenetic regulation of stem cell pluripotency and provides a framework for exploring alternative factor-based reprogramming strategies.

- 30507607: An Oct4-Centered Protein Interaction Network in Embryonic Stem Cells (diagnostic rank 79; saved top-100 rank 79).

Transcription factors, such as Oct4, are critical for establishing and maintaining pluripotent cell identity. Whereas the genomic locations of several pluripotency transcription factors have been reported, the spectrum of their interaction partners is underexplored. Here, we use an improved affinity protocol to purify Oct4-interacting proteins from mouse embryonic stem cells (ESCs). Subsequent purification of Oct4 partners Sall4, Tcfcp2l1, Dax1, and Esrrb resulted in an Oct4 interactome of 166 proteins, including transcription factors and chromatin-modifying complexes with documented roles in self-renewal, but also many factors not previously associated with the ESC network. We find that Esrrb associated with the basal transcription machinery and also detect interactions between transcription factors and components of the TGF-beta, Notch, and Wnt signaling pathways. Acute depletion of Oct4 reduced binding of Tcfcp2l1, Dax1, and Esrrb to several target genes. In conclusion, our purification protocol allowed us to bring greater definition to the circuitry controlling pluripotent cell identity.

### First three returned papers

- Rank 1, 24530633: Identification and characterization of subpopulations in undifferentiated ES cell culture. (unjudged).
- Rank 2, 23208167: Catalytic-Independent Functions of PARP-1 Determine Sox2 Pioneer Activity at Intractable Genomic Loci. (unjudged).
- Rank 3, 11011905: Pioneer Transcription Factors Target Partial DNA Motifs on Nucleosomes to Initiate Reprogramming (unjudged).

### Explanation

The tokenizer splits OCT3/4 into oct3 and 4. Both listed papers instead use Oct4. It also keeps interacts distinct from interactions/interacting, and remodeling distinct from modifying. The first result obtains most of its score from oct3, while one listed paper is at 79 and the other at 162.

The high-ranked paper mentions the query's exact acronym but is not listed in this query's judgments. That does not prove it irrelevant. The lexical representation favors exact forms over the interaction relation requested by the query.

Possible later investigation (not implemented): Discuss controlled abbreviation normalization and word/character n-gram experiments on development queries; do not assume they will improve results.

The companion weak_results.json contains full returned abstracts and token-level score contributions.

## Query 4: Retrieved relevant paper but poor placement in the first ten

Query: 1-1% of colorectal cancer patients are diagnosed with regional or distant metastases.

nDCG@10: 0.0000; Recall@100: 1.0000; reciprocal rank @10: 0.0000.

### Supplied expected papers

- 22942787: Relation between Medicare screening reimbursement and stage at diagnosis for older patients with colon cancer. (diagnostic rank 13; saved top-100 rank 13).

CONTEXT Medicare's reimbursement policy was changed in 1998 to provide coverage for screening colonoscopies for patients with increased colon cancer risk, and expanded further in 2001 to cover screening colonoscopies for all individuals. OBJECTIVE To determine whether the Medicare reimbursement policy changes were associated with an increase in either colonoscopy use or early stage colon cancer diagnosis. DESIGN, SETTING, AND PARTICIPANTS Patients in the Surveillance, Epidemiology, and End Results Medicare linked database who were 67 years of age and older and had a primary diagnosis of colon cancer during 1992-2002, as well as a group of Medicare beneficiaries who resided in Surveillance, Epidemiology, and End Results areas but who were not diagnosed with cancer. MAIN OUTCOME MEASURES Trends in colonoscopy and sigmoidoscopy use among Medicare beneficiaries without cancer were assessed using multivariate Poisson regression. Among the patients with cancer, stage was classified as early (stage I) vs all other (stages II-IV). Time was categorized as period 1 (no screening coverage, 1992-1997), period 2 (limited coverage, January 1998-June 2001), and period 3 (universal coverage, July 2001-December 2002). A multivariate logistic regression (outcome = early stage) was used to assess temporal trends in stage at diagnosis; an interaction term between tumor site and time was included. RESULTS Colonoscopy use increased from an average rate of 285/100,000 per quarter in period 1 to 889 and 1919/100,000 per quarter in periods 2 (P<.001) and 3 (P vs 2<.001), respectively. During the study period, 44,924 eligible patients were diagnosed with colorectal cancer. The proportion of patients diagnosed at an early stage increased from 22.5% in period 1 to 25.5% in period 2 and 26.3% in period 3 (P<.001 for each pairwise comparison). The changes in Medicare coverage were strongly associated with early stage at diagnosis for patients with proximal colon lesions (adjusted relative risk period 2 vs 1, 1.19; 95% confidence interval, 1.13-1.26; adjusted relative risk period 3 vs 2, 1.10; 95% confidence interval, 1.02-1.17) but weakly associated, if at all, for patients with distal colon lesions (adjusted relative risk period 2 vs 1, 1.07; 95% confidence interval, 1.01-1.13; adjusted relative risk period 3 vs 2, 0.97; 95% confidence interval, 0.90-1.05). CONCLUSIONS Expansion of Medicare reimbursement to cover colon cancer screening was associated with an increased use of colonoscopy for Medicare beneficiaries, and for those who were diagnosed with colon cancer, an increased probability of being diagnosed at an early stage. The selective effect of the coverage change on proximal colon lesions suggests that increased use of whole-colon screening modalities such as colonoscopy may have played a pivotal role.

### First three returned papers

- Rank 1, 10958594: Nationwide trends in incidence, treatment and survival of colorectal cancer patients with synchronous metastases (unjudged).
- Rank 2, 23639838: Surgical Resection for Patients with Solid Brain Metastases: Current Status (unjudged).
- Rank 3, 52188256: Global cancer statistics 2018: GLOBOCAN estimates of incidence and mortality worldwide for 36 cancers in 185 countries. (unjudged).

### Explanation

The supplied relevant paper is at rank 13. Its title/abstract lacks regional, distant and metastases, while the first result contains metastases repeatedly and receives a large score contribution from that word. This produces Recall@100 of 1 but nDCG@10 and RR@10 of 0.

The first paper is topically plausible but unjudged for this query. This is a failure against the supplied benchmark expectation, not proof that the first result is useless. The unusual original query wording 1-1% is preserved as supplied, not corrected.

Possible later investigation (not implemented): Inspect term weighting and title/body effects as later controlled experiments. Keep the original query and judgments intact.

The companion weak_results.json contains full returned abstracts and token-level score contributions.
