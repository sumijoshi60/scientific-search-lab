import unittest
from types import SimpleNamespace

import numpy as np
from scipy import sparse

from rocchio_filtered import FilteredRocchioRanker


class ToyVectorizer:
    def get_feature_names_out(self):
        return np.array(["vaccine", "the", "s", "trials"])

    def transform(self, queries):
        return sparse.csr_matrix([[.8, .6, 0, 0] if q == "vaccine the" else [0, 0, 0, 0]
                                  for q in queries], dtype=float)


def toy():
    return SimpleNamespace(vectorizer=ToyVectorizer(),
                           matrix=sparse.csr_matrix([[.5, .5, .5, .5]]),
                           ids=["A"], documents=[dict(_id="A", title="A", text="")])


class FilteredChecks(unittest.TestCase):
    def test_feedback_filter_preserves_original_and_hand_calculation(self):
        base = toy()
        before = base.matrix.copy()
        ranker = FilteredRocchioRanker(base, expansion_terms=1)
        vector, trace = ranker.expand("vaccine the")
        # Original 'the' remains .6 but receives no extra .1 feedback.
        expected = np.array([.9, .6, 0, .1])
        expected /= np.linalg.norm(expected)
        np.testing.assert_allclose(vector.toarray()[0], expected, atol=1e-12)
        self.assertEqual([t["term"] for t in trace["added_terms"]], ["trials"])
        self.assertEqual(set(trace["filtered_feedback_terms"]), {"the", "s"})
        self.assertEqual((before != base.matrix).nnz, 0)
        self.assertTrue(sparse.issparse(vector))

    def test_disabled_feedback_and_unknown_query(self):
        ranker = FilteredRocchioRanker(toy(), beta=0)
        vector, trace = ranker.expand("vaccine the")
        np.testing.assert_allclose(vector.toarray()[0], [.8, .6, 0, 0])
        self.assertEqual(trace["status"], "feedback_disabled")
        self.assertEqual(ranker.search("unknown"), [])
        self.assertEqual(ranker.search(""), [])


if __name__ == "__main__":
    unittest.main()
