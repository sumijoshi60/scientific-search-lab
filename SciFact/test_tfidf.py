"""Small hand-worked checks for the baseline representation, not retrieval quality."""

import math
import unittest

import numpy as np
from scipy import sparse

from build_tfidf import document_text, make_vectorizer


class TfidfChecks(unittest.TestCase):
    def test_hand_calculated_weights(self):
        vectorizer = make_vectorizer()
        matrix = vectorizer.fit_transform(["sleep sleep memory", "sleep stress", "exercise memory"])
        self.assertTrue(sparse.isspmatrix_csr(matrix))
        frequent_idf = math.log(4 / 3) + 1
        rare_idf = math.log(4 / 2) + 1
        for term, expected in (("sleep", frequent_idf), ("memory", frequent_idf), ("stress", rare_idf)):
            self.assertAlmostEqual(vectorizer.idf_[vectorizer.vocabulary_[term]], expected)
        self.assertAlmostEqual(matrix[0, vectorizer.vocabulary_["sleep"]], 2 / math.sqrt(5))
        self.assertAlmostEqual(matrix[0, vectorizer.vocabulary_["memory"]], 1 / math.sqrt(5))
        self.assertEqual(matrix[0, vectorizer.vocabulary_["stress"]], 0)

    def test_keep_negation_numbers_and_single_letters(self):
        analyzer = make_vectorizer().build_analyzer()
        self.assertEqual(analyzer("A B12 is NOT 20%—no effect."), ["a", "b12", "is", "not", "20", "no", "effect"])
        self.assertEqual(analyzer("Cells cell"), ["cells", "cell"])
        self.assertEqual(document_text(dict(title="Sleep", text="memory")), "Sleep\nmemory")

    def test_query_uses_fitted_vocabulary_and_idf(self):
        vectorizer = make_vectorizer()
        vectorizer.fit(["sleep memory", "exercise memory"])
        original_idf = vectorizer.idf_.copy()
        original_vocab = vectorizer.vocabulary_.copy()
        known = vectorizer.transform(["sleep"])
        self.assertEqual(known[0, original_vocab["sleep"]], 1)
        self.assertEqual(vectorizer.transform(["zzzxxyyunknown"]).nnz, 0)
        self.assertEqual(vectorizer.vocabulary_, original_vocab)
        np.testing.assert_array_equal(vectorizer.idf_, original_idf)


if __name__ == "__main__":
    unittest.main()
