# Country Wikipedia Search Project Plan

Build a learning and portfolio project that answers questions by returning relevant passages from 50 country Wikipedia articles. Use Python for TF-IDF and cosine similarity, and SQLite for storage.

For example, a question such as “What is the capital of Nepal?” should return a passage identifying Kathmandu as the capital, with the country and source URL. The system retrieves existing text; it does not generate new answers.

## Agreed approach

- Discuss each new step before implementation. Read-only inspection is allowed to understand the project, but create or modify files, run experiments, or change the algorithm only when the user explicitly asks. Explain steps incrementally because this is a learning project.
- Search short passages rather than entire articles to return more precise results.
- Implement TF-IDF and cosine similarity ourselves first to understand the calculations.
- Use 40 countries for development and reserve 10 for final testing.
- Preserve readable text for results. Apply tokenization, lowercase conversion, and stop-word removal separately when creating search vectors.
- Start with a small working search before adding an interface or advanced features.

## Development steps

### 1 Choose countries and save the split

Select 50 countries and randomly assign 40 to development and 10 to testing. Save the assignment and random seed so the experiment can be repeated. Do not use test questions to choose settings.

### 2 Create the SQLite database

Start with the `articles` and `passages` tables described below. Add evaluation tables when needed. SQLite stores the content; Python calculates the search scores.

### 3 Collect and clean a few development articles

Begin with 3–5 development countries:

1. Download each Wikipedia article.
2. Extract the main article text, excluding menus and navigation.
3. Keep this original extracted text.
4. Create a cleaned copy by removing citation markers, reference lists, and other clutter while preserving sentences and paragraphs.
5. Save both versions with the country, URL, download date, and split.

Keeping the original extracted text allows us to revise cleaning without downloading everything again.

### 4 Create searchable passages

Start with short paragraphs from the cleaned text. Save each passage with its article ID and position. Retain readable punctuation and capitalization for display.

### 5 Implement the first search

1. Preprocess the passages consistently.
2. Build a vocabulary containing their unique tokens.
3. Count term occurrences in each passage: `TF(term, passage) = count`.
4. Count passages containing each term and calculate `IDF(term) = ln(N / df(term))`, where `N` is the number of development passages, not countries.
5. Multiply TF by IDF to create each passage vector.
6. Divide each nonzero vector by its magnitude to normalize it.
7. Process a query using the same vocabulary, preprocessing, and saved IDF values, then normalize it.
8. Calculate the dot product between normalized query and passage vectors. This equals their cosine similarity.
9. Sort scores and return the highest-ranking positive results with their sources.

Ignore words outside the vocabulary. Handle zero-length vectors without dividing by zero. If the query has no weighted vocabulary terms or every score is zero, return a clear no-match message. A positive score alone does not guarantee that a passage answers the question.

**First milestone:** Enter a question and retrieve a useful passage from a few development articles stored in SQLite.

### 6 Expand and improve using all 40 development countries

Collect and process the remaining development articles, then fit the vocabulary and IDF on all development passages. Create development questions with expected answers. Use these to inspect failures and choose passage size, preprocessing, and any ranking rules. Country filtering is an optional improvement to evaluate, not a requirement for the first version.

### 7 Freeze the settings

Save the vocabulary, IDF values, preprocessing settings, passage settings, and development vectors. Model artifacts can be stored in local files. Record the settings used for the final experiment.

### 8 Index the 10 test articles

Collect, clean, and split them using the frozen procedure. Convert their passages to vectors using the existing vocabulary and IDF values without fitting again. Keep all 50 countries searchable during evaluation.

The system must have access to the test article text to retrieve answers. Holding out countries means avoiding their questions and answer labels when tuning the method; it does not mean hiding their source passages during search.

### 9 Evaluate on unseen test questions

Use five questions per test country initially, giving 50 test questions. Include different factual topics, such as capitals, currencies, languages, and geography, where the source provides an answer.

Record whether an answering passage appears in:

- The first result: top-1 answer success.
- Any of the first three results: top-3 answer success.

Judge whether the passage actually answers the question, rather than merely containing the expected answer word. Record failures and example outputs. Do not adjust settings against this test set and then describe the same set as untouched final testing.

### 10 Prepare the portfolio version

Add a simple interface after the retrieval pipeline works. Include setup instructions, a database diagram, an explanation of the calculations, evaluation results, and examples of limitations.

## Database outline

| Table | Fields | When to add |
| --- | --- | --- |
| `articles` | `id`, `country`, `url`, `downloaded_at`, `split`, `original_text`, `cleaned_text` | Beginning |
| `passages` | `id`, `article_id`, `position`, `text` | Beginning |
| `questions` | `id`, `article_id`, `question`, `expected_answer`, optional supporting passage ID | Evaluation |
| `evaluation_results` | `id`, `run_id`, `question_id`, `passage_id`, `rank`, `score`, `answers_question` | Evaluation |

`passages.article_id` links each passage to its source article. Questions belong to the development or test set through their article. Store experiment settings with each evaluation run so results can be reproduced.

Article text does not require manual labeling for TF-IDF. Question and answer labels are used to measure retrieval quality.

## Limits to document

- Word overlap does not provide language understanding, and paraphrased questions may fail.
- A highly ranked passage may mention query words without answering the question.
- Words found only in test articles are ignored by the frozen vocabulary, potentially including country names.
- The 40/10 split measures transfer to unseen country articles under this setup; it does not guarantee that overfitting is eliminated.

## Current status

The 50 countries are saved in `countries.txt`. The script `split_countries.py` uses seed `42` to save 40 countries in `development_countries.txt` and 10 in `test_countries.txt`. The split has been checked for correct counts, no overlap, and complete coverage of the original list. Preserve these files for the experiment.

The script `create_database.py` created `search.db` with `articles` and `passages` tables, now populated by the collection scripts. Table structure, unique constraints, the split constraint, foreign key enforcement, and database integrity have been checked. Run `python3 create_database.py` to initialize the database when setting up the project again; existing tables and records are preserved.

Collection is complete for all 50 countries: 40 development articles, 10 test articles, and 6,820 passages. Each article has its original extracted text and cleaned text saved in SQLite. The first country, Nepal, has 106 passages; its capital and geography information were checked during the initial prototype.

The full API response, download timestamp, and revision ID for every country are cached in `data/raw/`. The file `data/collection_report.json` records per-country counts and revisions, plus the final validation results. All 50 countries resolve to distinct source articles. The saved seed-42 split is unchanged, every article has nonempty ordered passages matching its cleaned text, numeric citation markers are absent, and database integrity and foreign key checks pass.

This first extractor keeps prose paragraphs and excludes tables, lists, captions, navigation, and reference sections from search content. Some facts may occur only in the excluded structures. Passage IDs may change when an article is reprocessed; add evaluation labels after the passage settings are frozen. Collection checks establish structural consistency, not whether every possible question has an answer in the extracted prose.

Initial passage inspection and preprocessing are complete. Sampled passages from Nepal, France, and Japan are readable. A few development paragraphs are heading fragments, such as “Pollution”; review passage selection when developing ranking rules.

The script `preprocess.py` provides the shared `tokenize(text)` function for both passages and queries. It normalizes Unicode and case, removes possessive endings, separates punctuation, and removes a small explicit stop-word list. Repeated words, accents, numbers, and negation words are preserved. This baseline does not stem words or preserve commas and decimal points within numbers. Source text in SQLite stays unchanged. A preview containing the first passage and tokens for Nepal, France, and Japan is saved in `data/preprocessing_preview.json`.

Term frequency calculation is complete. The script `build_term_frequencies.py` uses the shared tokenizer and counts each token's occurrences separately within each development passage. The results cover 40 articles, 5,524 passages, and 331,680 token occurrences. Counts are saved in `data/term_frequencies.json`, linked to their passage IDs, article IDs, countries, and positions. Three examples with readable source text are saved in `data/tf_preview.json`. Counts were checked against all development passages, test passages are excluded, and SQLite content remains unchanged.

Vocabulary and IDF calculation are complete. The script `build_idf.py` reads the saved term frequencies and counts each token once per passage, regardless of its within-passage frequency. The 5,524 development passages contain 31,652 unique tokens. The sorted vocabulary is saved in `data/vocabulary.json`; `data/idf.json` stores each token's document frequency and IDF, using `ln(5524 / df)`. Its source hash links the fitted statistics to the exact term-frequency file. A few readable examples are saved in `data/idf_preview.json`.

Checks confirmed development-only passage coverage, the formula for all saved tokens, and correct handling of repeated words within a passage. A synthetic example confirmed that a token present in every passage receives IDF zero. This step writes derived JSON files and does not modify SQLite.

TF-IDF vector construction is complete. The script `build_tfidf.py` multiplies the saved raw term counts by their fitted IDF values and divides each passage vector by its magnitude. It has saved 5,524 normalized development vectors in `data/tfidf_vectors.json`, linked to their passage IDs. All vectors have 31,652 possible vocabulary dimensions; only nonzero weights are stored as token-keyed dictionaries. There are no zero vectors in the current development data.

Checks confirmed every saved weight and magnitude, unit length for every vector, matching source hashes, and development-only passage coverage. Synthetic checks covered zero vectors, unknown terms, and unchanged direction when term counts are scaled. Source text in SQLite remains unchanged. Three calculation examples are saved in `data/tfidf_preview.json`.

Basic query processing and ranking are complete in `search.py`. The search engine loads saved development vectors and IDF values, checks source artifact hashes and passage identities, preprocesses the query, applies the saved IDF values, and normalizes its vector. It computes cosine similarity as a dot product, returns positive scores in descending order, and displays the top three passages with country names and source URLs. Unknown terms are ignored and empty query vectors produce a no-match message. SQLite remains unchanged.

Mathematical checks matched an independent cosine formula, including both vector magnitudes. Additional checks covered top-k results, ordering, repeated searches, unknown terms, and empty queries. Three development examples are saved in `data/search_preview.json`.

The first retrieval-quality checks show a limitation: questions about the capitals of Nepal, Japan, and France do not return the desired answer passages in the top three. Raw term frequency lets passages repeating a country name outrank passages answering the specific question. Correct cosine calculations alone do not guarantee an answering passage.

The initial development question set is now saved in `data/development_questions.json`. It contains 20 questions, four each for Nepal, Japan, France, Brazil, and Australia. Categories are capital, language, geography, government, history, and currency. Every question includes a unique ID, country, category, question text, expected answer, and verified supporting passage IDs. All IDs have been checked against the existing development passages and the evidence for each answer has been inspected. The set is a small initial diagnostic sample, not a comprehensive assessment of all 40 development countries.

All 20 questions have been reviewed with the user. Japan's history question was clarified to name the Meiji Restoration; other questions were retained. Questions were authored from stored source passages without running new searches to select them; capital questions build on earlier development examples whose failures were already known.

The evaluator `evaluate.py` ran the question set and saved the original `data/evaluations/baseline_001.json`. That original file remains unchanged, with its initial 8 verified-correct results and 52 pending judgments. Historical evaluation files use schema version 1 with binary judgments; the current evaluator uses schema version 2 with separate review status and relevance. Forty-eight tests pass across `test_evaluate.py`, `test_log_tf.py`, `test_query_coverage.py`, `test_country_aware.py`, and `test_country_query.py`.

All 52 pending question–passage pairs have now been reviewed by the assistant at the user's request. Each judgment has a written reason in `data/evaluations/baseline_001_review_copy.json`, and the rescored final run is `data/evaluations/baseline_001_reviewed.json`. Two previously unlisted results were correct: passage 2134 for Japan's prefecture count (`dev_007`) and passage 7519 for Brazil's official language (`dev_014`). Their IDs were added to `data/development_questions.json` and the reviewed run's label snapshot. The other 50 pending results were marked incorrect. No pending reviews remain.

The reviewed baseline scores are top-1 success 6/20 (30%) and top-3 success 8/20 (40%). These are results on the small development question set, not final held-out test performance. Original rankings, scores, and text are preserved; the algorithm, database, and vector artifacts are unchanged. Reviewed-run metadata records the original baseline hash, updated label hash, and review provenance.

The user clarified that Everest's available reference precision should be required: 8,848.86 metres or an equivalent conversion. Passage 2017 gives a different height and remains a nonanswer under that rule. The user also considers the Meiji-period date range useful context even though it does not explicitly date the Restoration event. This motivated separating partial relevance from direct answers, rather than treating every nonanswer as equally unhelpful.

The latest reviewed baseline is `data/evaluations/baseline_001_relevance.json`. All 60 results are reviewed: 10 `direct_answer`, 6 `partially_relevant`, and 44 `irrelevant`. The six partial judgments have explicit contextual reasons, including the Meiji-period passage. Only direct answers count toward answer success, so top-1 remains 30% and top-3 remains 40%. Supporting passage IDs have not been changed during this reclassification. All three earlier evaluation files and the search algorithm, question set, database, and ranking artifacts are preserved. The new file records its parent run, original-file hash, migration policy, review rubric, notes, and current evaluator hash.

The first ranking experiment, logarithmic TF, is implemented as an optional mode. For positive counts it uses `1 + ln(count)`, with zero for absent terms, applied consistently to both passage and query vectors. Vocabulary, IDF, tokenization, passage boundaries, and the development question set are unchanged. Raw TF remains the default and all baseline artifacts and evaluation files are preserved.

The log-TF vectors and calculation examples are saved in `data/tfidf_vectors_log.json` and `data/tfidf_preview_log.json`. The original experiment run is `data/evaluations/log_tf_001.json`. It reuses 18 prior judgments for exact matches of question text, expected answer, passage ID, and passage text; 13 other returned passages were verified direct answers through supporting IDs. That original file is preserved with its initial 29 pending results. Completed review is saved separately as described below.

Final development results after review: log TF has direct answers first for 7/20 questions (35%) and within the first three for 12/20 (60%). The completed raw-TF baseline had 6/20 top-1 (30%) and 8/20 top-3 (40%). This is a gain of 5 percentage points for top-1 and 20 points for top-3 on these 20 development questions. Log TF has not solved every failure: the Nepal-capital query still ranks a passage about Nepal Academy first. These are development results, not held-out test performance.

All 5,524 log-TF vectors were independently checked against the formula and normalized lengths. The default raw-TF search reproduces the original baseline rankings and scores for all 20 questions. Preservation hashes confirm that the original database, source count/IDF/vocabulary artifacts, raw vector files, question set, and historical evaluation runs are unchanged.

Review is complete in `data/evaluations/log_tf_001_review_copy.json`, with final rescored output in `data/evaluations/log_tf_001_reviewed.json`. The user confirmed the first five new judgments for Nepal's capital and official-language questions, then delegated the remaining 24 to the assistant. Of those 24, four were direct answers and 20 were irrelevant; every decision has an explanatory note. The final run contains 17 direct-answer results, four partially relevant results, and 39 irrelevant results across 60 returned passages, with no pending reviews.

New supporting IDs were added to the question set: Japan's capital (`dev_005`, passage 2163), the French Fifth Republic (`dev_012`, passages 3737 and 3726), and Australia's capital (`dev_017`, passage 8290). Canberra's passage is accepted because it explicitly identifies the federal capital, despite its historical framing; the note explains the distinction from Melbourne's temporary-capital role. None of these newly added question–passage pairs occurs in the raw baseline's returned results, so its metrics remain unchanged. Original query wording, rankings, similarity scores, text, database, vectors, and algorithm code were preserved during review. The final run records the updated label hash, original experiment hash, review provenance, and a per-question baseline comparison.

Top-3 gains are Nepal's province count (`dev_003`), Japan's major-island count (`dev_006`), the French Revolution's starting year (`dev_011`), Australia's capital (`dev_017`), and Australia's state count (`dev_020`). The regression is France's official language (`dev_010`), whose direct answer fell out of the top three. The single top-1 gain is Australian federation (`dev_019`).

The user chose query-term coverage as the next experiment on top of log TF. This optional ranking mode is now implemented without changing vectors, IDF, vocabulary, tokenization, passage boundaries, or the question set. Raw TF with pure cosine remains the default. Test articles have only been collected and checked for collection integrity; no test questions or ranking results have been used to tune the method.

## Query term coverage experiment

Coverage is the number of distinct known query terms present in a passage divided by the number of distinct known query terms. Repeated query terms do not inflate coverage and out-of-vocabulary terms are excluded from its denominator. Presence is read from the existing development term counts, including known terms with zero IDF that are absent from sparse vectors. Queries with no nonzero vector still return no matches.

The experiment uses `ranking score = cosine similarity * coverage`. This is a composite ranking score, not pure cosine similarity. Each returned result records `score`, `cosine_similarity`, `query_term_coverage`, and `matched_query_terms` separately. Ranking uses the combined score over all development passages, with passage IDs as deterministic tie breakers.

```bash
python3 search.py "What is the capital of Nepal?" --tf log --ranking coverage
```

The verified answering passage for Nepal's capital (1786) moves from log-TF rank 6 to coverage rank 2. The Academy passage (1878), which matches only `nepal`, is penalized for 50% coverage. However, first place is passage 1833 about foreign relations: it contains `nepal` and mentions Israel's capital, so it receives full coverage without answering Nepal's capital question. Coverage does not establish the correct relationship between matching words.

The original experiment is saved in `data/evaluations/log_tf_coverage_001.json`, using the same 20 development questions. It reuses 21 unchanged question–passage judgments from the reviewed log-TF run; 26 other results matched verified supporting IDs. This original file remains unchanged with its initial 13 pending results and unset aggregate rates.

Review of all 13 new results is complete at the user's request: two are direct answers, one is partially relevant, and ten are irrelevant. Every decision has a written reason in `data/evaluations/log_tf_coverage_001_review_copy.json`; final rescored results are in `data/evaluations/log_tf_coverage_001_reviewed.json`. The final run contains 28 direct-answer results, three partially relevant results, and 29 irrelevant results, with no pending reviews.

Final coverage scores are top-1 success 11/20 (55%) and top-3 success 19/20 (95%). Compared with log TF alone (35% and 60%), this is an increase of 20 and 35 percentage points, respectively. The raw-TF baseline remains 30% and 40%. These are development-question results, not held-out performance, and the same small set has guided the experiments.

Two supporting IDs were added: Nepal's capital (`dev_001`, passage 1850) and Brazil's capital (`dev_013`, passage 7541). The former explicitly identifies Kathmandu as the capital; the latter explicitly identifies Brasília as the new federal capital despite its historical architectural framing. Neither new question–passage pair appears in the corresponding prior raw-TF or log-TF results, so their prior scores do not change. Labels were updated in the question set and the reviewed run's snapshot. The original experiment, earlier evaluations, all scores and ranking positions, vectors, database, and algorithm code were preserved during review.

Top-1 gains over log TF are Nepal's official language (`dev_002`), Nepal's province count (`dev_003`), France's capital (`dev_009`), and the French Revolution's starting year (`dev_011`). Top-3 gains are Nepal's capital (`dev_001`), Nepal's official language (`dev_002`), Everest's height (`dev_004`), the Meiji Restoration year (`dev_008`), France's capital (`dev_009`), France's official language (`dev_010`), and Australia's currency (`dev_018`). There are no top-1 or top-3 regressions on these questions. Brazil's eastern-ocean question (`dev_015`) is the sole remaining top-3 failure. The final file records provenance, updated label hashes, and the per-question comparison.

The following command has already been run; choose a new run ID only if intentionally repeating it:

```bash
python3 evaluate.py --tf log --ranking coverage --run-id log_tf_coverage_001 --reuse-reviews data/evaluations/log_tf_001_reviewed.json
python3 -m unittest test_evaluate.py test_log_tf.py test_query_coverage.py
```

Evaluation metadata records the selected ranking mode and formula. The CLI distinguishes composite score, cosine, and coverage; pure-cosine modes retain their original scores and order. Checks independently recomputed combined scores and the global top three for all 20 questions, verified safe review reuse, and reproduced the previous raw-TF and log-TF rankings. Preservation hashes confirm that all historical runs, original data, labels, and vector artifacts are unchanged.

The coverage review and comparison are complete. The user chose to focus on short factual questions first and broaden development evaluation before considering broader questions or freezing final settings. The fresh question set is now drafted and source-verified as described below. Do not promote coverage as the default or implement further ranking changes without discussion. Raw TF with pure cosine remains the default. No test-country evaluation has been performed.

## Fresh factual development questions

The separate file `data/development_questions_fresh.json` contains 20 questions, four each for Canada, Egypt, Indonesia, Kenya, and Switzerland. All five are development countries whose articles already contribute to the development index; their questions are new, not their indexed article text. None overlaps the five countries in the original question set, and no held-out test countries are included. IDs run from `fresh_001` to `fresh_020` without colliding with the original IDs.

The topics are two capital questions, four language questions, five government questions, four history questions, four geography questions, and one currency question. Each record uses the same question, expected-answer, and verified supporting-ID fields as the original set. Every listed passage exists in SQLite, belongs to the corresponding development country, and has been inspected for the requested fact. Questions were selected from source text without running search or examining rankings for these new questions.

Log TF plus coverage remained fixed for the fresh check. The algorithm, database, IDF, vocabulary, raw count, and log-vector versions used for that check are identified by the source hashes recorded in `data/evaluations/log_tf_coverage_001_reviewed.json`; subsequent optional retrieval changes are recorded separately below. The pre-evaluation question file's SHA-256 is `16edb1371ef0230ca39bc399901ca2dd1390c8b5115201265e70c8c91933ecd5`. All 20 questions were reviewed against their listed source passages before evaluation; the only wording change was `fresh_003`, asking “How many provinces and how many territories does Canada have?” to require separate counts rather than a combined total. That pins the questions before observing new search results; later supporting-ID additions are documented below. It is not a declaration that the final held-out-test model is frozen.

Drafting choices and review rules:

- Canada asks for both official languages at the federal level, and both province and territory counts. Multi-part questions require all requested components in an answering passage.
- The Suez question asks for both connected seas. Indonesia's geography question asks for both oceans.
- Indonesia's language accepts Indonesian or its equivalent name Bahasa Indonesia; those are aliases, not two required languages.
- Kenya's independence question asks for a full date, so the year alone is insufficient. Equivalent date formats are acceptable.
- Switzerland asks for the seat of national government rather than assuming an official-capital designation, and asks for national languages rather than conflating them with official-language rules.
- The Swiss-franc question explicitly refers to becoming the single currency in 1850, which the stored prose supports. Currency questions for Egypt and Indonesia were omitted because their extracted prose did not explicitly identify the currencies.

The user reviewed the set and approved clarifying Canada's province/territory question. The original fresh evaluation is saved in `data/evaluations/fresh_log_tf_coverage_001.json`. This file remains unchanged with its initial 15 verified direct-answer passages, 45 pending results, and null aggregate rates.

For the fresh evaluation, only the evaluation harness changed: `evaluate.py` accepts `--questions`, defaults to the original question file if omitted, and records the selected file's path, hash, and count. It rejects replacing the question set during `--rescore`, which must use saved question and result snapshots. No retrieval algorithm, TF/IDF setting, vocabulary, vector, database, or original question-set changes were made. Checks confirmed the selected set, correct initial pending/verified labeling, and source-file hashes; all 29 code tests passed at implementation.

The assistant has now reviewed all 45 pending results at the user's request. Five are additional direct answers, ten are partially relevant, and 30 are irrelevant. The working review is saved in `data/evaluations/fresh_log_tf_coverage_001_review_copy.json`; final rescored output is `data/evaluations/fresh_log_tf_coverage_001_reviewed.json`. Every new judgment has a written reason. All 60 results are reviewed: 20 direct-answer results, ten partial results, and 30 irrelevant results.

Final fresh-set answer success is top-1 12/20 (60%) and top-3 17/20 (85%). The original 20-question set scored 55% and 95% with the same log-TF-plus-coverage algorithm. These are different development sets, so the difference is not an algorithm-change effect. The fresh check used a fixed algorithm, but the questions still come from articles already used in the development index; this is not the final held-out-country evaluation.

At the initial fresh-set review, five supporting IDs were added only to the fresh question set: Canada provinces/territories (`fresh_003`, 7213 and 7208), Canadian Confederation (`fresh_004`, 7186), Suez connected seas (`fresh_007`, 5572), and Indonesia's official language (`fresh_009`, 2831). Questions and expected answers are unchanged. The label-file SHA-256 after that initial review was `ac15131d1e3b28cd1890c84d8cb1825ef0da0506160f2acb6ed08a14c3b67de2`; subsequent supporting-ID additions are recorded in the country-aware review below. The original pre-run hash remains in the original run and reviewed run's collection provenance. Rankings, scores, text, old verified judgments, algorithm code, database, vectors, original question set, and every earlier evaluation file were preserved during that review.

Contextual judgments are explicitly recorded: the Suez passage describing the Mediterranean-to-Indian-Ocean route via the Red Sea is accepted as supplying both requested seas; Indonesia's strait-traffic passage is partial because it does not explicitly locate the country between the named oceans; and the Swiss-language-use paragraph is partial because it mentions languages without explicitly identifying which four have national status. Historical province/canton counts are contextual only and do not satisfy current-count questions.

The three top-3 failures are Canada's capital (`fresh_001`), Egypt's northern sea (`fresh_006`), and Kenya's southeastern ocean (`fresh_016`). Top-1 misses also include Canadian Confederation, the Suez seas, Kenya's full independence date, Swiss national languages, and the current canton count. Review findings did not trigger any algorithm adjustments.

The following command has already been run; do not reuse the same run ID:

```bash
python3 evaluate.py --questions data/development_questions_fresh.json --tf log --ranking coverage --run-id fresh_log_tf_coverage_001
```

The fresh review and metrics are complete. The user chose further development and approved the country-aware retrieval experiment below before held-out testing. Since fresh-set failures now guide development, the fresh questions are also tuning/development data, not an untouched final test. The ten held-out countries remain unevaluated.

## Country aware retrieval experiment

Country-aware retrieval is now available as an optional `--country-aware` mode in search and evaluation. It detects whole country-name word sequences from `countries.txt` in the query, ignoring case and allowing possessive punctuation. It does not use the evaluation JSON's country field, expected answers, or supporting IDs to select scope. Substring matches are prevented, so India does not match Indonesia. Demonyms and aliases such as Canadian, Swiss, French, or Britain are intentionally not expanded in this experiment.

If exactly one distinct listed country is named, only that country's indexed passages are scored. Repeating the same country still counts as one. If none or multiple are named, retrieval falls back to global search. If the single detected country has no passages in the current development index, search returns an explicit not-indexed message and does not search other countries. This availability behavior was checked with synthetic fixtures; no held-out-country questions or article content were evaluated.

The query vector, passage vectors, IDF, tokenization, and cosine-times-coverage formula remain unchanged. Filtering only changes the candidate set; retained passages keep their original scores and relative order. Global raw-TF, log-TF, and coverage modes reproduce earlier scores and rankings. Raw TF with global pure cosine remains the default; the new mode must be requested explicitly.

```bash
python3 search.py "Which ocean borders Kenya to the southeast?" --tf log --ranking coverage --country-aware
```

Both development sets have been evaluated with log TF plus coverage plus country-aware retrieval, using their respective completed global-coverage runs for safe judgment reuse:

```bash
python3 evaluate.py --tf log --ranking coverage --country-aware --run-id country_aware_001 --reuse-reviews data/evaluations/log_tf_coverage_001_reviewed.json
python3 evaluate.py --questions data/development_questions_fresh.json --tf log --ranking coverage --country-aware --run-id fresh_country_aware_001 --reuse-reviews data/evaluations/fresh_log_tf_coverage_001_reviewed.json
python3 -m unittest test_evaluate.py test_log_tf.py test_query_coverage.py test_country_aware.py
```

These run IDs already exist. Results are `data/evaluations/country_aware_001.json` and `data/evaluations/fresh_country_aware_001.json`. Single-country filtering applies to 15/20 original questions and 16/20 fresh questions; the rest use global fallback. Examples of fallback are Japanese/French/Canadian/Swiss wording, landmark-only questions, and Brazil's independence question, which names both Brazil and Portugal.

The original automatic run files remain unchanged with 15 pending results on the original set and 17 on the fresh set. All 32 new results have now been semantically reviewed by the assistant at the user's request, with a written reason for each decision. Original-set review found one additional direct answer, three partial results, and eleven irrelevant results. Fresh-set review found two additional direct answers, four partial results, and eleven irrelevant results.

Working reviews are `data/evaluations/country_aware_001_review_copy.json` and `data/evaluations/fresh_country_aware_001_review_copy.json`. Final rescored files are `data/evaluations/country_aware_001_reviewed.json` and `data/evaluations/fresh_country_aware_001_reviewed.json`. No reviews remain pending. The original set contains 31 direct-answer results, six partial results, and 23 irrelevant results; the fresh set contains 24 direct-answer results, 14 partial results, and 22 irrelevant results.

Final original-set country-aware success is top-1 14/20 (70%) and top-3 20/20 (100%), compared with global log TF plus coverage at 55% and 95%. Final fresh-set success is top-1 14/20 (70%) and top-3 19/20 (95%), compared with global coverage at 60% and 85%. These are development-set outcomes, not final held-out accuracy. Top-3 success means at least one direct answer among the first three, not that all returned passages are correct.

Original-set top-1 gains are France's official language (`dev_010`), Brazil's eastern ocean (`dev_015`), and Australia's currency (`dev_018`); the top-3 gain is Brazil's eastern ocean. Fresh-set top-1 and top-3 gains are Egypt's northern sea (`fresh_006`) and Kenya's southeastern ocean (`fresh_016`). There are no top-1 or top-3 regressions on either question set. Canada's capital remains the sole fresh-set top-3 failure.

New verified supports were added to the corresponding question files and reviewed snapshots: France's official language (`dev_010`, 3709), Canada's official languages (`fresh_002`, 7191), and Kenya's bordering ocean (`fresh_016`, 6332). These pairs were absent from the corresponding global reference results, so prior metrics do not change. Historical adoption is accepted where the passage explicitly states the requested country-language relationship, rather than only language use or a superseded role. Kenya's tourism paragraph explicitly places its beaches in the Indian Ocean. Notes also explain why Bern's federal-city terminology and the four Swiss linguistic regions are partial rather than explicit government-seat or national-language-status evidence. Current label hashes, original-run hashes, review provenance, and per-question comparisons are recorded in the final files.

Egypt's northern-sea question and Kenya's southeastern-ocean question now return verified direct answers first. Canada's capital question still places same-country distractions first, so country filtering does not resolve word-sense confusion such as capital punishment. Nepal's foreign-relations passage also remains above its capital answer because both are from Nepal. Hard filtering may exclude useful passages in other countries' articles, so assess regressions before adopting it.

Each question records `retrieval_scope` with mode, reason, detected countries, selected country, and candidate count. Evaluation settings record indexed passage count and retrieval policy, and new run provenance includes the hash of `countries.txt`. All 40 scoped queries were independently checked against globally ranked candidates, confirming unchanged retained scores and correct filtering/fallback. All 38 tests pass. Data, question labels, country names, vector artifacts, and all prior evaluation files are preserved.

The country-aware review and comparison are complete. All original runs, earlier judgments, score components, passage text, retrieval scopes, indexed vectors, database, country-name list, and algorithm code were preserved during review. Only supporting labels and separate review/result files changed. The user subsequently discussed and approved the country-mention query experiment below. Do not add aliases, change defaults, or begin held-out testing without discussion. Raw TF with global pure cosine remains the default.

## Country mention omission experiment

The optional `--omit-country-terms` flag requires `--country-aware`. After the original query selects exactly one indexed country, matched country mentions are removed only from the scoring text. Country detection now returns character spans in the original query, with case normalization and possessive handling. Removing those spans preserves identical words outside the name: in “How many states does the United States have?”, the separate word `states` remains. Repeated mentions of the same selected country are all removed.

Original query text remains in the output. `query_preparation` records scoring text, original/scoring tokens, matched and removed spans, whether omission was applied, and its reason. The query TF-IDF vector and coverage terms use only the scoring tokens. Passage vectors, IDF values, normalization, score formula, and country candidate scope do not change. No or multiple detected countries keep the original query. Unindexed countries retain the not-indexed response. If removal leaves no tokens or no nonzero known weights, the original scoring query is retained.

```bash
python3 search.py "What is the capital of Canada?" --tf log --ranking coverage --country-aware --omit-country-terms
```

For this query, scoring tokens are now just `capital`; the Ottawa passage (7167) ranks first with score about 0.089410, followed by the capital-punishment passage (7249) at about 0.074620. Canada Act and religion passages have no matching scoring terms and are omitted. There are only two positive results, so the program returns two rather than filling the third slot with zero-score text. This fixes the inspected Canada query but does not resolve capital's different meanings in general.

Two development experiments are saved: `data/evaluations/country_query_001.json` and `data/evaluations/fresh_country_query_001.json`. They use the same question sets, log TF, coverage scoring, country scopes, and frozen passage vectors. Omission applies to 15/20 original queries and 16/20 fresh queries; the other queries retain their original scoring text. The commands below have already been run and their run IDs cannot be reused:

```bash
python3 evaluate.py --tf log --ranking coverage --country-aware --omit-country-terms --run-id country_query_001 --reuse-reviews data/evaluations/country_aware_001_reviewed.json
python3 evaluate.py --questions data/development_questions_fresh.json --tf log --ranking coverage --country-aware --omit-country-terms --run-id fresh_country_query_001 --reuse-reviews data/evaluations/fresh_country_aware_001_reviewed.json
python3 -m unittest test_evaluate.py test_log_tf.py test_query_coverage.py test_country_aware.py test_country_query.py
```

The original-set run has 60 results: 29 verified direct answers, 19 reused judgments, and 12 pending results. It currently has verified direct answers first for 13/20 questions and in the top three for 19/20. The fresh-set run has 59 results: 23 verified direct answers, 22 reused judgments, and 14 pending results. It currently has verified direct answers first for 13/20 and in the top three for 18/20. These are incomplete verified counts, not finalized rates; all aggregate rates remain null until the 26 new results are reviewed. The previous completed country-aware runs scored 70%/100% on the original set and 70%/95% on the fresh set. The new experiment is mixed so far and must not be adopted based only on the improved Canada example.

All 48 tests pass. Independent checks reconstructed scoring text from source spans and recomputed global candidate rankings for all 40 questions. Previous raw-TF, log-TF, coverage, and country-aware configurations reproduce their earlier scores and ranks when omission is disabled. Preservation hashes confirm that question labels, source texts, database, country names, TF/IDF/vocabulary artifacts, passage vectors, and every previous evaluation file are unchanged. Only search/evaluation code, tests, documentation, and new experiment files were added or updated. No held-out-country evaluation or vector refitting occurred.

The 26 pending results have now been manually reviewed against their full questions and expected answers. Separate working reviews are `data/evaluations/country_query_001_review_copy.json` and `data/evaluations/fresh_country_query_001_review_copy.json`; final rescored runs are `data/evaluations/country_query_001_reviewed.json` and `data/evaluations/fresh_country_query_001_reviewed.json`. No pending reviews remain. New judgments contain two direct answers: Nepal explicitly comprising seven provinces (dev_003, passage 1827) and Bern explicitly selected as the seat of government (fresh_017, passage 4610). The reviewed files preserve these verified pairs for future review reuse; question files and original runs remain unchanged. Other new results contain relevant but incomplete context or unrelated material. All 119 returned question-passage results across the two runs now have judgments, including existing verified supports and reused reviews.

| Development set | Previous top-1 | Omission top-1 | Previous top-3 | Omission top-3 |
| --- | --- | --- | --- | --- |
| Original 20 questions | 14/20 (70%) | 13/20 (65%) | 20/20 (100%) | 19/20 (95%) |
| Fresh 20 questions | 14/20 (70%) | 13/20 (65%) | 19/20 (95%) | 18/20 (90%) |
| Combined 40 questions | 28/40 (70%) | 26/40 (65%) | 39/40 (97.5%) | 37/40 (92.5%) |

Original-set final relevance counts are 30 direct answers, 10 partial results, and 20 irrelevant results. Fresh-set counts are 24 direct answers, 16 partial results, and 19 irrelevant results (Canada has only two positive matches). These are question-passage judgments, not distinct passage counts. Only direct answers count toward success.

Canada's capital improves at both top-1 and top-3. Top-1 regresses for Brazil's capital, Egypt's northern sea, and Indonesia's province count. Top-3 regresses for Australia's state count, Indonesia's province count, and Kenya's independence date. The net change is minus two successful questions at each cutoff across 40 development questions. Therefore this experiment does not support adopting unconditional country-mention omission. It remains optional for reproducibility; defaults, algorithm code, indexed vectors, database, question files, and all earlier evaluations are unchanged. No held-out-country testing occurred.

The review and comparison are complete. Recommended next discussion: retain country-aware retrieval without omission as the stronger evaluated configuration, inspect why losing the country term promotes distractors, and agree on the next controlled experiment before implementation.

## Review of remaining top-1 failures

Reviewed the stronger configuration: logarithmic TF + query-term coverage + country-aware retrieval, with country-mention omission disabled. Sources are `data/evaluations/country_aware_001_reviewed.json` and `data/evaluations/fresh_country_aware_001_reviewed.json`. Each has six top-1 failures (12/40 combined). Existing judgments and precision requirements were retained. Search was rerun read-only over the development index to check ranks and inspect query-term contributions. The saved first three passage IDs and scores were reproduced for all 12 failed questions. For each question the first verified supporting result was located in the complete positive-score ranking.

| ID and question topic | Wrong first passage | First verified answer | Diagnosis |
| --- | --- | --- | --- |
| dev_001: Nepal capital | 1833, foreign relations, score 0.220713 | 1786, rank 2, 0.209650 | The word capital refers to Jerusalem/Israel. Nepal appears five times versus three in the answer; the larger normalized Nepal contribution outweighs the answer's capital contribution. The wrong passage is longer, so length alone does not explain this case. |
| dev_004: Everest height | 2017, 8,848 metres, 0.263761 | 1814, rank 3, 0.162427 | The stored passages disagree in precision/value. Under the agreed rubric the answer must give the available 8,848.86 metres. Both passages match all query tokens, but the answer is embedded in a much larger paragraph. TF-IDF has no rule for selecting the required measurement. |
| dev_006: Japan's major islands | 5108, Finland's islands, 0.114203 | 2100, rank 2, 0.109197 | Japanese is not recognized as Japan, so retrieval stays global. Finland lacks Japanese but matches many, major, islands, archipelago; Japan matches Japanese, major, islands, archipelago. Equal coverage does not protect the entity requirement. |
| dev_008: Meiji Restoration year | 2115, Restoration without its year, 0.158196 | 2101, rank 3, 0.085353 | The wrong passage repeats Meiji and mentions Restoration but supplies other dates. The answer states restoration of imperial power in 1868 without the word Meiji. Exact token overlap favors the incomplete passage; merely detecting a date would be insufficient. |
| dev_017: Australia's capital | 8348, state/territory capital-city statistics, 0.154690 | 8290, rank 2, 0.091317 | City and capital refer to subnational capitals. The answer names Canberra but lacks city and serves, reducing coverage to 50% versus 75% for the wrong result. |
| dev_020: Australia's state count | 8292, wartime United States alliance, 0.163242 | 8325, rank 2, 0.153288 | States refers to the United States, not Australian administrative divisions. Both results match Australia and states; country filtering does not disambiguate references inside a country's article. |
| fresh_001: Canada's capital | 7174, Canada Act, 0.176089 | 7167, rank 4, 0.138335 | The short wrong passage repeats Canada four times and lacks capital. Its cosine of 0.352179 survives the 50% coverage penalty and exceeds the answer's full-coverage score. Rank 2 additionally confuses capital with capital punishment. |
| fresh_004: Canadian Confederation year | 7218, military spending, 0.076563 | 7186, rank 2, 0.063064 | Canadian is not recognized as Canada, so retrieval stays global, although the first result happens to be Canadian. Canadian appears five times with year in the wrong passage; the answer matches Canadian and Confederation. Both have 40% coverage. Generic words can substitute for the key event under the current score. |
| fresh_007: Suez Canal's connected seas | 5558, nationalisation/Suez Crisis, 0.110048 | 5572, rank 2, 0.104978; explicit sea pair also in 5640, rank 3 | Sea does not match seas, and connects does not match connect. The top three match only Suez and canal (40% coverage). Repeated canal names favor the historical distractor rather than the connection fact. |
| fresh_015: Kenya independence date | 6407, basketball performance to date, 0.107920 | 6275, rank 2, 0.097588 | Date has a different meaning in the sports passage. Date + Kenya receives the same 50% coverage as independence + Kenya; the short sports passage scores higher despite lacking independence. |
| fresh_018: Swiss national languages | 4664, language learning, 0.191307 | 4659, rank 2, 0.173983 | The wrong passage discusses multilingualism without specifying which four languages have national status. Repetition of Switzerland and languages outweighs the answer's full coverage. Both paragraphs have similar token lengths, so shortening alone is not a sufficient diagnosis. |
| fresh_020: Swiss canton count | 4561, 19 cantons in 1803, 0.157103 | 4606, rank 2, 0.115893 | A historical count beats the current 26-canton answer. Both match Swiss, confederation, cantons (50% coverage); repeated Swiss and the lower vector magnitude favor the historical paragraph. Swiss is not recognized as Switzerland, although the top results are already Swiss. |

The answer is already ranked second for nine failures and third for two; Canada's answer is fourth, explaining the sole top-3 failure. These are ranking/evidence-selection failures rather than missing verified answer passages. A retrieved paragraph can contain the expected city or number while still referring to the wrong entity, event, time, or official status. Existing semantic review must therefore remain separate from keyword matching.

Observed issues overlap: word meaning and relationships (capital, states, date); generic question wording competing with key content; country adjectives not recognized (Japanese, Canadian, Swiss); exact inflections (sea/seas, connect/connects); long mixed-topic paragraphs in some cases; and numeric or historical evidence conflicts. Paragraph length is not a universal cause. For example, Nepal's wrong first result has 92 preprocessed tokens versus 77 in the answer, while Switzerland's language distractor and answer have 73 and 68. Everest's answer, however, has 247 versus 48 in the higher-ranked conflicting-height passage. These counts use the project's current tokenizer, not raw word counts.

Recommended next discussion: a small controlled experiment matching regular word inflections, such as sea/seas and connect/connects, before replacing paragraph retrieval with sentence retrieval. The Suez failure provides direct evidence for this hypothesis, but improvement is not guaranteed and this does not resolve entity, historical, or measurement conflicts. Country-adjective aliases are a separate candidate; in two of the three affected failures the leading results already belong to the right country, so aliases alone cannot fix them. Compare any agreed experiment on both development sets, retain the current configuration as the reference, and check regressions. No algorithm changes, new labels, or held-out evaluation were made during this review.

## Snowball English stemming experiment

The user authorized implementing, evaluating, manually reviewing, and reporting the complete experiment without further prompts. The experiment uses Snowball English stemming from `snowballstemmer==3.1.1` (https://pypi.org/project/snowballstemmer/3.1.1/). This is stemming, not dictionary lemmatization: stems can be incomplete words, and related derivations may merge as well as regular grammatical variants. No aliases, question-specific rules, new stop words, sentence splitting, or country-term omission were added.

`normalization.py` applies the unchanged tokenizer (including its stop-word policy) and then stems tokens. `build_stem_index.py` merges the existing development token counts by stem, sums raw counts before log TF, recomputes passage document frequencies and IDF, and builds fresh L2-normalized log-TF vectors. The separate files are `data/stemmed/term_frequencies.json`, `vocabulary.json`, `idf.json`, and `tfidf_vectors_log.json`. They contain the same 40 development articles and 5,524 passages. Vocabulary decreases from 31,652 to 24,306 terms. Merging saved counts was independently verified against tokenizing and stemming every source development passage; it is equivalent to stemming before counting. No held-out article enters this index.

Search and evaluation accept `--normalization snowball` with `--tf log`. The default remains `none` and existing indices remain available. Queries and passages use the same token normalization; coverage is measured over distinct known stems. Country detection still operates on the original query and exact country-name spans, retaining the earlier fallback behavior. English stemming does not add Japanese/Canadian/Swiss country aliases. Stemming version and index sources are checked, while evaluation settings and source hashes record the separate artifacts and implementation. The Snowball package is installed in the existing project virtual environment and pinned in `requirements.txt`; baseline search still works without importing the optional package.

Commands used (the run IDs below are already saved and cannot be reused):

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python build_stem_index.py
.venv/bin/python evaluate.py --tf log --ranking coverage --country-aware --normalization snowball --run-id stemming_001 --reuse-reviews data/evaluations/country_aware_001_reviewed.json
.venv/bin/python evaluate.py --questions data/development_questions_fresh.json --tf log --ranking coverage --country-aware --normalization snowball --run-id fresh_stemming_001 --reuse-reviews data/evaluations/fresh_country_aware_001_reviewed.json
.venv/bin/python evaluate.py --rescore data/evaluations/stemming_001_review_copy.json --run-id stemming_001_reviewed
.venv/bin/python evaluate.py --rescore data/evaluations/fresh_stemming_001_review_copy.json --run-id fresh_stemming_001_reviewed
```

The automatic runs contained 14 and 12 pending question-passage pairs. All 26 were manually read against their questions and expected answers. Separate review copies retain reasons and timestamps, and final rescored files are `data/evaluations/stemming_001_reviewed.json` and `data/evaluations/fresh_stemming_001_reviewed.json`. No pending results remain. No new pending passage supplied a complete direct answer; related but incomplete information was marked partial and wrong meanings/aspects were irrelevant. For example, Kenya's independence year alone is partial for the question asking the full date, and market capitalization is irrelevant to Canada's capital city. Existing verified/reused judgments were preserved. All 120 returned question-passage results now have judgments. Original-set relevance totals: 29 direct, 12 partial, 19 irrelevant; fresh-set totals: 22 direct, 17 partial, 21 irrelevant. Only direct answers count toward top-1/top-3 success.

| Development set | Reference top-1 | Stemming top-1 | Reference top-3 | Stemming top-3 |
| --- | --- | --- | --- | --- |
| Original 20 | 14/20 (70%) | 14/20 (70%) | 20/20 (100%) | 18/20 (90%) |
| Fresh 20 | 14/20 (70%) | 16/20 (80%) | 19/20 (95%) | 19/20 (95%) |
| Combined 40 | 28/40 (70%) | 30/40 (75%) | 39/40 (97.5%) | 37/40 (92.5%) |

Top-1 gains: Japanese major-island count (dev_006), Australia's capital (dev_017), Canadian Confederation year (fresh_004), Suez connected seas (fresh_007), and Swiss national languages (fresh_018). Top-1 regressions: France's capital (dev_009), French Revolution starting year (dev_011), and Egyptian independence declaration year (fresh_008). Top-3 regressions: French Revolution starting year (dev_011) and Australia's state count (dev_020); there are no top-3 gains. These differences are recorded per question in each final file's `comparison` field, alongside reference hashes and before/after summaries.

The Suez hypothesis is supported: sea/seas and connect/connects now share stems, and an existing verified answer ranks first (5572, with another direct answer 5640 second). However broader stemming has costs: capital and capitalization both become `capit`, and date/dating both become `date`. Canada's top result is now a stock-market capitalization passage (7220), while Kenya's leading result discusses archaeological dating and only supplies the independence year. Stemming also changes IDF, normalized weights, and coverage throughout the vocabulary, so do not attribute every rank change to one word collision or compare raw score magnitudes across the two feature spaces as if they used the same IDF.

Validation: all 54 tests pass, including six new stemming tests. Independent integration checks recomputed all 5,524 term counts from development database text, all passage DFs and IDFs, all normalized vectors, and full candidate rankings for every one of the 40 evaluation questions. Metrics were recounted separately, and review edits preserve ranks, scores, text and previously verified judgments. Six historical evaluation configurations reproduce their original top-three IDs and scores with normalization disabled. Preservation hashes confirm that all 93 pre-existing JSON/data artifacts, database, source texts, labels, split/country files, original indices and historical evaluations are unchanged. Source fingerprints in new runs match current files. No held-out evaluation was performed.

Conclusion: mixed development evidence. Top-1 rises by five percentage points overall, while top-3 falls by five percentage points. This is not an across-the-board improvement. Keep stemming optional and retain log TF + coverage + country-aware retrieval without stemming as the established reference pending discussion. No default was changed, no additional experiment was started, and no held-out testing occurred. A possible next discussion is whether to test narrower grammatical normalization rather than broader stemming; this is a proposal, not an implementation decision.

To inspect the optional experiment manually:

```bash
.venv/bin/python search.py "Which two seas does the Suez Canal connect?" --tf log --ranking coverage --country-aware --normalization snowball
```

## Running the logarithmic TF experiment

```bash
python3 build_tfidf.py --tf log
python3 search.py "What is the capital of Nepal?" --tf log
```

The builder writes separate log-TF artifacts. Omitting `--tf log` from search keeps raw-TF baseline behavior. Search checks that the chosen index's TF mode matches the query weighting.

The following evaluation command has already been run; choose a new run ID if intentionally repeating it:

```bash
python3 evaluate.py --tf log --run-id log_tf_001 --reuse-reviews data/evaluations/baseline_001_relevance.json
python3 -m unittest test_evaluate.py test_log_tf.py
```

Review reuse transfers labels only to unchanged question–passage pairs with identical expected answers and passage text. It does not assign relevance to genuinely new results. The reference run hash and reused-review provenance are recorded. The selected index and actual TF formula are included in evaluation settings and source hashes. `--rescore` continues to calculate metrics from saved reviews without reranking; it cannot be combined with TF-selection or review-reuse options.

## Development question evaluation design

The search receives only the `question` string, without the country label, expected answer, or supporting passage IDs. A returned ID in `supporting_passage_ids` is already verified and immediately receives `review_status: reviewed`, `relevance: direct_answer`, and `review_source: supporting_passage_ids`. Other results initially receive `review_status: pending`, `relevance: null`, and `review_source: null`.

Manual review changes status to `reviewed` and assigns one of `direct_answer`, `partially_relevant`, or `irrelevant`. The evaluator validates that pending results have no relevance label, reviewed results have a valid label, and verified supporting IDs remain direct answers. Merely containing an answer word or discussing the same country is insufficient. Useful contextual information about the requested aspect or event can be partial; unrelated aspects, other entities, and conflicting answers are irrelevant. Review notes explain these semantic choices. Labels do not affect ranking.

If an unlisted passage directly answers the question, add its ID to the verified labels. Partial or irrelevant passages do not enter supporting IDs. Recompute earlier versions' metrics after labels change so comparisons use the same labels. Supporting IDs are not exhaustive and should be reverified if passages are reprocessed.

Top-1 success means the first result is a direct answer. Top-3 success means at least one of the first three results is a direct answer. Partial relevance does not count toward either measure. A per-question outcome can be true even while other results await review, but unknown outcomes remain null. Questions with no returned results fail both measures. Overall rates remain null until every returned passage is reviewed. The summary reports relevance counts separately from pending reviews. Questions and evaluation runs are saved as JSON; planned database tables for questions and evaluation results have not been added.

## Running the evaluator

```bash
python3 evaluate.py --run-id baseline_001
python3 -m unittest test_evaluate.py
```

The baseline run already exists. Existing run files are never overwritten; choose a different run ID only when intentionally creating a new search evaluation. Each run records question and label snapshots, settings, full result text, scores, and hashes of the source files, search code, index artifacts, and database for reproducibility. The evaluator sends only question text to search and does not automatically accept answer-word matches.

For manual review of a version 2 run, first copy it. In the copy, set each inspected result's `review_status` to `reviewed` and its `relevance` to `direct_answer`, `partially_relevant`, or `irrelevant`, adding explanatory review notes. Then recompute metrics without rerunning search. For example, after creating and reviewing a new copy of the latest baseline:

```bash
python3 evaluate.py --rescore data/evaluations/baseline_001_relevance_copy.json --run-id baseline_001_relevance_rescored
```

The example copy and rescored output immediately above have not been created. Rescoring reads relevance and the label snapshot from the supplied file, writes a new run, and preserves its parent run ID and source hash. It does not automatically edit the question set or import newer supporting labels. If labels change, apply the same verified label updates to all compared runs before rescoring. Keep original rankings and scores intact. Review notes and verification methods retain manual-review provenance even when a later `review_source` points to supporting IDs.

Rescoring a legacy version 1 file safely migrates a copy to version 2: `correct` becomes reviewed/direct_answer; `needs_review` becomes pending/null; and `incorrect` becomes pending/null because a binary failure alone cannot distinguish partial relevance from irrelevance. Prior binary review notes are retained under `previous_review`. Such migrated failures must be reclassified before final rates are available. Original legacy files are never edited.

## Searching development passages

```bash
python3 search.py "What is the capital of Nepal?"
python3 search.py "What is the capital of Japan?" --top-k 5
```

Use `--json` for complete structured output, including query tokens, ignored terms, normalized query weights, scores, and passage metadata. The default is three results across the 5,524 development passages. There is no country filter or answer generation in the current baseline. Scores express weighted lexical similarity, not answer confidence. Rebuild the index after changing passage content or preprocessing.

## Creating TF-IDF vectors

```bash
python3 build_tfidf.py
```

The normalized vectors are derived data. The script verifies that saved TF, vocabulary, and IDF artifacts match before building vectors and records their hashes in the output. Rebuild vectors whenever any of these inputs change. Empty vectors are kept empty to avoid division by zero; vocabulary terms with IDF zero are omitted from stored weights.

For Nepal's first passage, the raw TF-IDF weight of `nepal` is approximately 12.453. The magnitude of the entire passage vector is approximately 46.021, so the normalized weight is approximately 0.27059. This denominator uses every token weight in that passage, not just the words selected for an example.

## Calculating IDF

```bash
python3 build_idf.py
```

Document frequency counts passages containing a token, not occurrences within a passage. For example, `capital` occurs in 211 development passages and has IDF approximately 3.265; `kathmandu` occurs in 23 passages and has IDF approximately 5.481. The sorted vocabulary fixes the order of token positions for later vectors. Regenerate the vocabulary and IDF after regenerating term frequencies, then rebuild any dependent vectors.

## Calculating term frequencies

```bash
python3 build_term_frequencies.py
```

For this baseline, TF is the raw count within one passage, without division by passage length. A token occurring three times has TF 3. Each passage's saved `term_counts` dictionary contains these counts; `token_count` records all occurrences and `unique_token_count` records the number of distinct tokens. The saved JSON is derived data and should be regenerated when passages or preprocessing change.

For example, in Nepal's first passage, `nepal` occurs 3 times, `south` 2 times, and `capital` and `kathmandu` once each after preprocessing. These counts apply only to that passage, not to the entire article.

## Previewing preprocessing

To see how a question becomes tokens:

```bash
python3 preprocess.py --text "What is the capital of Nepal?"
```

The resulting tokens are `capital` and `nepal`. To preview stored development passages:

```bash
python3 preprocess.py --country Nepal --limit 2
```

Run without arguments to inspect the first passage of Nepal, France, and Japan. The passage preview reads SQLite in read-only mode and excludes test countries. The `--output data/preprocessing_preview.json` option saves the preview as JSON instead of printing it.

## Running the collection script

The project uses a local Python virtual environment. To set it up again:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Run from the project folder:

```bash
.venv/bin/python collect_articles.py Nepal
```

The script reuses the cached download and replaces that country's saved passages in one database transaction. Use `--refresh` to download a fresh revision. Other saved country names can be passed in quotes, for example `"South Korea"`. Keep test countries out of development work.

To collect or rebuild all 50 articles from their cached sources:

```bash
.venv/bin/python collect_all_articles.py
```

The batch script downloads only missing sources, processes countries sequentially, pauses before new downloads, and retries temporary failures with longer waits for rate-limit responses. It writes a fresh collection report when it finishes. The validation summary in the current report records the separate checks performed after the completed batch.

API reference: [MediaWiki article parsing](https://www.mediawiki.org/wiki/API:Parsing_wikitext).
