"""Meaningful representation/ranking checks for isolated experiment models."""

import math
import unittest
from importlib.util import find_spec

import numpy as np

HAS_EXPERIMENTS = all(find_spec(name) is not None for name in ("rank_bm25", "snowballstemmer"))
if HAS_EXPERIMENTS:
    from experiment_models import ExperimentRanker, stem_tokens
    from run_experiments import bootstrap_intervals


@unittest.skipUnless(HAS_EXPERIMENTS, "Install requirements-experiments.txt for optional experiment checks")
class ExperimentChecks(unittest.TestCase):
    def setUp(self):
        self.docs = [dict(_id="1", title="sleep", text="memory"),
                     dict(_id="2", title="sleep", text="stress"),
                     dict(_id="3", title="exercise", text="memory")]

    def test_bm25_hand_worked_term(self):
        model = ExperimentRanker(self.docs, dict(kind="bm25"))
        results = model.search("stress", 3)
        self.assertEqual([r["document_id"] for r in results], ["2"])
        self.assertAlmostEqual(results[0]["score"], math.log(2.5 / 1.5))

    def test_title_boost_does_not_refit_idf_on_repeated_titles(self):
        base = ExperimentRanker(self.docs, dict(kind="tfidf"))
        boost = ExperimentRanker(self.docs, dict(kind="tfidf", title_weight=3))
        np.testing.assert_array_equal(base.vectorizer.idf_, boost.vectorizer.idf_)
        self.assertGreater(boost.matrix[0, boost.vectorizer.vocabulary_["sleep"]], base.matrix[0, base.vectorizer.vocabulary_["sleep"]])

    def test_stemming_negation_and_unknown_queries(self):
        self.assertEqual(stem_tokens("interacts interactions"), ["interact", "interact"])
        self.assertIn("not", stem_tokens("not interacting"))
        model = ExperimentRanker(self.docs, dict(kind="tfidf", stemming=True))
        self.assertEqual(model.search("zzzxxyyunknown"), [])

    def test_constant_deltas_have_exact_bootstrap_interval(self):
        intervals = bootstrap_intervals(np.array([.1, .1, .1]), [[0, 1], [2]], draws=100)
        np.testing.assert_allclose(intervals["query_percentile_95"], [.1, .1])
        np.testing.assert_allclose(intervals["shared_relevant_paper_cluster_percentile_95"], [.1, .1])


if __name__ == "__main__":
    unittest.main()
