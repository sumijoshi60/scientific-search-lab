"""Run evaluator behavior checks with: python3 -m unittest test_evaluate.py"""

from contextlib import redirect_stdout
from contextlib import redirect_stderr
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from evaluate import evaluate_questions, migrate_legacy_run, reuse_reviews, update_metrics


def question_result(question_id, relevances):
    return {
        "question_id": question_id,
        "supporting_passage_ids": [100],
        "results": [
            {"rank": rank, "passage_id": 100 if relevance == "direct_answer" else rank,
             "review_status": "pending" if relevance is None else "reviewed",
             "relevance": relevance}
            for rank, relevance in enumerate(relevances, start=1)
        ],
    }


class EvaluatorTests(unittest.TestCase):
    def test_known_top_three_success_does_not_resolve_top_one(self):
        question = question_result("q1", [None, "direct_answer"])
        summary = update_metrics([question])
        self.assertIsNone(question["top_1_success"])
        self.assertIs(question["top_3_success"], True)
        self.assertEqual(summary["pending_passage_reviews"], 1)
        self.assertIsNone(summary["top_1_success_rate"])
        self.assertIsNone(summary["top_3_success_rate"])

    def test_complete_metrics_include_no_result_failures(self):
        questions = [
            question_result("q1", ["direct_answer"]),
            question_result("q2", ["irrelevant", "direct_answer"]),
            question_result("q3", ["irrelevant"]),
            question_result("q4", []),
        ]
        summary = update_metrics(questions)
        self.assertTrue(summary["review_complete"])
        self.assertEqual(summary["questions_without_results"], 1)
        self.assertEqual(summary["top_1_success_rate"], 0.25)
        self.assertEqual(summary["top_3_success_rate"], 0.5)

    def test_manual_correct_answer_is_accepted_even_if_id_unlisted(self):
        question = question_result("q1", ["irrelevant"])
        question["results"][0]["relevance"] = "direct_answer"
        summary = update_metrics([question])
        self.assertEqual(summary["top_1_success_rate"], 1.0)
        self.assertEqual(question["results"][0]["review_source"], "manual_review")

    def test_unreviewed_lower_results_keep_final_rates_pending(self):
        question = question_result("q1", ["direct_answer", None])
        summary = update_metrics([question])
        self.assertIs(question["top_1_success"], True)
        self.assertIs(question["top_3_success"], True)
        self.assertFalse(summary["review_complete"])
        self.assertIsNone(summary["top_3_success_rate"])

    def test_only_question_text_is_searched_and_answer_word_is_not_a_label(self):
        class FakeEngine:
            passages = {100: {"country": "Nepal"}}
            calls = []

            def search(self, query, top_k):
                self.calls.append((query, top_k))
                return {
                    "tokens": ["capital", "nepal"], "ignored_terms": [],
                    "message": "Returned 1 matching passage(s).",
                    "results": [{"rank": 1, "passage_id": 200, "score": 0.5,
                                 "text": "Kathmandu has historic temples."}],
                }

        engine = FakeEngine()
        questions = [{
            "id": "q1", "country": "Nepal", "category": "capital",
            "question": "What is the capital of Nepal?", "expected_answer": "Kathmandu",
            "supporting_passage_ids": [100],
        }]
        evaluated = evaluate_questions(engine, questions)
        self.assertEqual(engine.calls, [(questions[0]["question"], 3)])
        self.assertEqual(evaluated[0]["results"][0]["review_status"], "pending")
        self.assertIsNone(evaluated[0]["results"][0]["relevance"])
        questions[0]["supporting_passage_ids"] = [999]
        with self.assertRaises(ValueError):
            evaluate_questions(engine, questions)

    def test_invalid_judgments_and_empty_evaluations_are_rejected(self):
        with self.assertRaises(ValueError):
            update_metrics([])
        with self.assertRaises(ValueError):
            update_metrics([question_result("q1", ["maybe"])])

    def test_rescore_preserves_original_and_never_calls_search(self):
        import evaluate

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "review_copy.json"
            original = json.dumps({
                "schema_version": 2,
                "run_id": "original", "settings": {"split": "development", "top_k": 3},
                "questions": [question_result("q1", ["irrelevant", "direct_answer"])],
            })
            source.write_text(original)
            with patch.object(evaluate, "OUTPUT_DIR", Path(directory)), \
                 patch("sys.argv", ["evaluate.py", "--rescore", str(source), "--run-id", "reviewed"]), \
                 patch.object(evaluate, "SearchEngine", side_effect=AssertionError("Search must not run")), \
                 redirect_stdout(io.StringIO()):
                evaluate.main()
            result = json.loads((Path(directory) / "reviewed.json").read_text())
            self.assertEqual(source.read_text(), original)
            self.assertEqual(result["parent_run_id"], "original")
            self.assertEqual(result["summary"]["top_1_success_rate"], 0.0)
            self.assertEqual(result["summary"]["top_3_success_rate"], 1.0)

    def test_partial_relevance_never_counts_as_answer_success(self):
        questions = [question_result("q1", ["partially_relevant", "irrelevant"])]
        summary = update_metrics(questions)
        self.assertTrue(summary["review_complete"])
        self.assertEqual(summary["top_1_success_rate"], 0.0)
        self.assertEqual(summary["top_3_success_rate"], 0.0)
        self.assertEqual(summary["pending_passage_reviews"], 0)
        self.assertEqual(summary["relevance_counts"]["partially_relevant"], 1)

    def test_review_status_and_relevance_must_agree(self):
        for status, relevance in (("pending", "partially_relevant"),
                                  ("reviewed", None), ("unknown", None)):
            question = question_result("q1", [None])
            question["results"][0].update(review_status=status, relevance=relevance)
            with self.subTest(status=status, relevance=relevance), self.assertRaises(ValueError):
                update_metrics([question])

    def test_supporting_id_cannot_be_partial(self):
        question = question_result("q1", ["direct_answer"])
        question["results"][0]["relevance"] = "partially_relevant"
        with self.assertRaises(ValueError):
            update_metrics([question])

    def test_legacy_incorrect_requires_reclassification_without_mutating_source(self):
        original = {
            "schema_version": 1, "settings": {},
            "questions": [{
                "question_id": "q1", "supporting_passage_ids": [100],
                "results": [
                    {"rank": 1, "passage_id": 1, "judgment": "incorrect",
                     "review_notes": "Related event but missing its date."},
                    {"rank": 2, "passage_id": 100, "judgment": "correct"},
                    {"rank": 3, "passage_id": 3, "judgment": "needs_review"},
                ],
            }],
        }
        snapshot = json.dumps(original)
        migrated = migrate_legacy_run(original)
        self.assertEqual(json.dumps(original), snapshot)
        self.assertEqual(migrated["schema_version"], 2)
        results = migrated["questions"][0]["results"]
        self.assertEqual(results[0]["review_status"], "pending")
        self.assertIsNone(results[0]["relevance"])
        self.assertIn("Related event", results[0]["previous_review"]["review_notes"])
        self.assertEqual(results[1]["relevance"], "direct_answer")
        self.assertEqual(results[2]["review_status"], "pending")
        self.assertNotIn("judgment", results[0])

    def test_known_support_is_reviewed_immediately(self):
        class FakeEngine:
            passages = {100: {"country": "Nepal"}}

            def search(self, query, top_k):
                return {"tokens": [], "ignored_terms": [], "message": "match",
                        "results": [{"rank": 1, "passage_id": 100, "score": 0.5}]}

        questions = [{"id": "q1", "country": "Nepal", "category": "capital",
                      "question": "Capital?", "expected_answer": "Kathmandu",
                      "supporting_passage_ids": [100]}]
        result = evaluate_questions(FakeEngine(), questions)[0]["results"][0]
        self.assertEqual(result["review_status"], "reviewed")
        self.assertEqual(result["relevance"], "direct_answer")
        self.assertEqual(result["review_source"], "supporting_passage_ids")

    def test_review_reuse_requires_matching_question_answer_id_and_text(self):
        old = question_result('q1', ['partially_relevant'])
        old.update(question='When was the event?', expected_answer='1868')
        old['results'][0]['text'] = 'Related period: 1868–1912.'
        reference = {'schema_version': 2, 'run_id': 'reference', 'questions': [old]}
        fresh = question_result('q1', [None])
        fresh.update(question=old['question'], expected_answer=old['expected_answer'])
        fresh['results'][0]['text'] = old['results'][0]['text']
        self.assertEqual(reuse_reviews([fresh], reference), 1)
        self.assertEqual(fresh['results'][0]['relevance'], 'partially_relevant')
        update_metrics([fresh])
        self.assertEqual(fresh['results'][0]['review_source'], 'reused_review')
        self.assertIs(fresh['top_3_success'], False)
        for changed in ('question', 'expected_answer', 'text', 'passage_id'):
            candidate = question_result('q1', [None])
            candidate.update(question=old['question'], expected_answer=old['expected_answer'])
            candidate['results'][0]['text'] = old['results'][0]['text']
            if changed in ('text', 'passage_id'):
                candidate['results'][0][changed] = 'different' if changed == 'text' else 999
            else:
                candidate[changed] = 'different'
            self.assertEqual(reuse_reviews([candidate], reference), 0)
            self.assertEqual(candidate['results'][0]['review_status'], 'pending')
            self.assertIsNone(candidate['results'][0]['relevance'])

    def test_selected_question_file_is_used_and_fingerprinted(self):
        import evaluate

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'alternate_questions.json'
            question = {'id': 'fresh_example', 'country': 'Canada', 'category': 'capital',
                        'question': 'Capital of Canada?', 'expected_answer': 'Ottawa',
                        'supporting_passage_ids': [100]}
            path.write_text(json.dumps([question]), encoding='utf-8')
            index = Path(directory) / 'index.json'
            index.write_text('{}', encoding='utf-8')
            engine = Mock()
            engine.passages = {100: {'country': 'Canada'}}
            engine.vectors = [{'passage_id': 100}]
            engine.index_path = index
            engine.search.return_value = {
                'tokens': ['capital', 'canada'], 'ignored_terms': [], 'message': 'match',
                'retrieval_scope': {'mode': 'country', 'selected_country': 'Canada',
                                    'detected_countries': ['Canada'], 'candidate_passages': 1},
                'results': [{'rank': 1, 'passage_id': 100, 'score': 0.5, 'text': 'The capital is Ottawa.'}],
            }
            with patch.object(evaluate, 'SearchEngine', return_value=engine) as constructor:
                run = evaluate.create_run('alternate', tf_mode='log', ranking_mode='coverage', questions_path=path,
                                          country_aware=True)
            constructor.assert_called_once_with(tf_mode='log', ranking_mode='coverage', country_aware=True,
                                                omit_country_terms=False)
            engine.search.assert_called_once_with('Capital of Canada?', top_k=3)
            self.assertEqual(run['questions'][0]['question_id'], 'fresh_example')
            self.assertEqual(run['question_set']['path'], str(path.resolve()))
            expected = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(run['question_set']['sha256'], expected)
            self.assertEqual(run['source_sha256'][str(path.resolve())], expected)
            self.assertEqual(run['summary']['top_1_success_rate'], 1.0)
            self.assertEqual(run['settings']['retrieval'], 'country_aware')
            self.assertIn('countries.txt', run['source_sha256'])
            self.assertEqual(run['questions'][0]['retrieval_scope']['selected_country'], 'Canada')

    def test_rescore_rejects_replacing_the_saved_question_set(self):
        import evaluate

        with patch('sys.argv', ['evaluate.py', '--rescore', 'saved.json', '--questions', 'different.json']), \
             patch.object(evaluate, 'SearchEngine') as constructor, \
             redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as raised:
                evaluate.main()
        self.assertEqual(raised.exception.code, 2)
        constructor.assert_not_called()


if __name__ == "__main__":
    unittest.main()
