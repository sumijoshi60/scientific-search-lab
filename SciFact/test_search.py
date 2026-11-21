"""Check cosine ranking against hand-worked vectors, including stable ties."""

import math
import unittest

from scipy import sparse

from search import rank_positive_scores


class RankingChecks(unittest.TestCase):
    def setUp(self):
        self.matrix = sparse.csr_matrix([[1, 0], [0, 1], [1 / math.sqrt(2), 1 / math.sqrt(2)]])
        self.ids = ["b", "c", "a"]

    def test_hand_calculated_cosines_and_top_k(self):
        results = rank_positive_scores(self.matrix, sparse.csr_matrix([[1, 0]]), self.ids, 2)
        self.assertEqual([row for row, _ in results], [0, 2])
        self.assertAlmostEqual(results[0][1], 1)
        self.assertAlmostEqual(results[1][1], 1 / math.sqrt(2))

    def test_ties_and_zero_score_policy(self):
        matrix = sparse.csr_matrix([[1, 0], [1, 0], [0, 1]])
        results = rank_positive_scores(matrix, sparse.csr_matrix([[1, 0]]), self.ids, 10)
        self.assertEqual(results, [(0, 1.0), (1, 1.0)])
        reversed_ids = ["z", "a", "b"]
        self.assertEqual([row for row, _ in rank_positive_scores(matrix, sparse.csr_matrix([[1, 0]]), reversed_ids, 1)], [1])

    def test_zero_vectors_and_invalid_k(self):
        self.assertEqual(rank_positive_scores(self.matrix, sparse.csr_matrix((1, 2)), self.ids, 5), [])
        with self.assertRaises(ValueError):
            rank_positive_scores(self.matrix, sparse.csr_matrix([[1, 0]]), self.ids, 0)


if __name__ == "__main__":
    unittest.main()
