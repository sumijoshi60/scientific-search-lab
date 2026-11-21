"""Check TF weighting and consistent passage/query search behavior."""

import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from build_tfidf import term_frequency, vectorize
from search import SearchEngine


class LogTFTests(unittest.TestCase):
    def test_weighting_damps_repetition_and_preserves_zero(self):
        self.assertEqual(term_frequency(0, "log"), 0)
        self.assertEqual(term_frequency(1, "log"), 1)
        self.assertAlmostEqual(term_frequency(10, "log"), 1 + math.log(10))
        self.assertLess(term_frequency(10, "log"), 10)
        self.assertEqual(term_frequency(10), 10)

    def test_raw_default_is_unchanged(self):
        raw, magnitude, normalized = vectorize({'a': 3, 'b': 4}, {'a': 1, 'b': 1})
        self.assertEqual(raw, {'a': 3, 'b': 4})
        self.assertEqual(magnitude, 5)
        self.assertEqual(normalized, {'a': 0.6, 'b': 0.8})

    def test_log_weights_are_normalized_and_use_frozen_idf(self):
        raw, magnitude, normalized = vectorize({'a': 10, 'b': 1}, {'a': 2, 'b': 3}, "log")
        self.assertAlmostEqual(raw['a'], 2 * (1 + math.log(10)))
        self.assertEqual(raw['b'], 3)
        self.assertAlmostEqual(magnitude, math.sqrt(raw['a'] ** 2 + 9))
        self.assertAlmostEqual(sum(w*w for w in normalized.values()), 1)
        self.assertEqual(vectorize({'unknown': 10}, {'a': 2}, "log"), ({}, 0.0, {}))
        self.assertEqual(vectorize({'common': 10}, {'common': 0}, "log"), ({}, 0.0, {}))

    def test_repeated_query_uses_the_selected_tf_mode(self):
        engine = SearchEngine.__new__(SearchEngine)
        engine.tf_mode = 'log'
        engine.ranking_mode = 'cosine'
        engine.country_aware = False
        engine.omit_country_terms = False
        engine.idf_values = {'nepal': 1, 'capital': 1}
        engine.vectors = [{'passage_id': 1, 'weights': {'nepal': 1}}]
        engine.passages = {1: {'passage_id': 1, 'text': 'Nepal'}}
        result = engine.search('Nepal Nepal Nepal Nepal capital')
        weights = result['query_weights']
        self.assertAlmostEqual(weights['nepal'] / weights['capital'], 1 + math.log(4))

    def test_index_mode_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'data').mkdir()
            (root / 'data/tfidf_vectors_log.json').write_text(json.dumps({'tf_mode': 'raw'}))
            with patch('search.PROJECT_DIR', root), self.assertRaisesRegex(ValueError, 'TF mode'):
                SearchEngine(tf_mode='log')

    def test_invalid_tf_settings_are_rejected(self):
        for count in (-1, 1.5):
            with self.assertRaises(ValueError):
                term_frequency(count, 'log')
        with self.assertRaises(ValueError):
            vectorize({}, {}, 'unknown')


if __name__ == '__main__':
    unittest.main()
