"""Check matched-span omission without changing passage vectors or labels."""

import unittest

from search import SearchEngine, find_country_mentions, omit_mentions
from test_country_aware import example_engine


def omission_engine():
    engine = example_engine()
    engine.omit_country_terms = True
    return engine


class CountryQueryTests(unittest.TestCase):
    def test_country_mention_is_removed_from_scoring_not_display(self):
        response = omission_engine().search('What is the capital of Nepal?')
        self.assertEqual(response['query'], 'What is the capital of Nepal?')
        self.assertEqual(response['tokens'], ['capital'])
        self.assertEqual(response['query_weights'], {'capital': 1.0})
        self.assertEqual(response['retrieval_scope']['selected_country'], 'Nepal')
        self.assertTrue(response['query_preparation']['omission_applied'])
        self.assertEqual([r['passage_id'] for r in response['results']], [1])

    def test_only_named_span_is_removed_from_united_states_query(self):
        query = 'How many states does the United States have?'
        mentions = find_country_mentions(query, ['United States'])
        self.assertEqual(len(mentions), 1)
        self.assertEqual(query[mentions[0]['start']:mentions[0]['end']], 'United States')
        remaining = omit_mentions(query, mentions)
        self.assertEqual(remaining, 'How many states does the have?')
        self.assertIn('states', remaining)

    def test_possessives_and_original_unicode_offsets(self):
        for query, name in [("JAPAN’S capital", 'Japan'), ("Japan's capital", 'Japan'),
                            ("ＪＡＰＡＮ’s capital", 'Japan'), ("ﬁji’s capital", 'Fiji')]:
            with self.subTest(query=query):
                mentions = find_country_mentions(query, [name])
                self.assertEqual(len(mentions), 1)
                self.assertEqual(omit_mentions(query, mentions), 'capital')
                self.assertEqual(mentions[0]['text'], query[:query.index(' capital')])

    def test_all_repeated_mentions_of_single_country_are_removed(self):
        response = omission_engine().search("Nepal's capital in Nepal")
        self.assertEqual(response['tokens'], ['capital'])
        self.assertEqual(len(response['query_preparation']['removed_mentions']), 2)

    def test_no_or_multiple_countries_do_not_change_scoring(self):
        for query in ('capital', 'Canadian capital', 'capital Nepal Canada'):
            with self.subTest(query=query):
                original = example_engine().search(query)
                response = omission_engine().search(query)
                self.assertEqual(response['results'], original['results'])
                self.assertEqual(response['query_weights'], original['query_weights'])
                self.assertFalse(response['query_preparation']['omission_applied'])

    def test_country_only_query_falls_back_to_original(self):
        response = omission_engine().search('What is Nepal?')
        original = example_engine().search('What is Nepal?')
        self.assertEqual(response['results'], original['results'])
        self.assertEqual(response['tokens'], original['tokens'])
        self.assertEqual(response['query_preparation']['omission_reason'], 'no_remaining_tokens')

    def test_oov_or_zero_weight_remainder_falls_back(self):
        for query in ('Nepal zzzunknown987', 'Nepal common'):
            engine = omission_engine()
            engine.idf_values['common'] = 0
            response = engine.search(query)
            self.assertFalse(response['query_preparation']['omission_applied'])
            self.assertEqual(response['query_preparation']['scoring_query'], query)
            self.assertEqual(response['query_preparation']['omission_reason'], 'no_remaining_weighted_terms')

    def test_unindexed_country_is_not_removed_or_searched_globally(self):
        response = omission_engine().search('capital of India')
        self.assertEqual(response['results'], [])
        self.assertEqual(response['retrieval_scope']['mode'], 'unavailable')
        self.assertFalse(response['query_preparation']['omission_applied'])

    def test_feature_requires_country_aware_retrieval(self):
        with self.assertRaisesRegex(ValueError, 'requires country-aware'):
            SearchEngine(omit_country_terms=True)

    def test_coverage_uses_only_remaining_query_terms(self):
        response = omission_engine().search('capital Nepal')
        self.assertEqual(response['known_query_terms'], ['capital'])
        self.assertEqual(response['results'][0]['matched_query_terms'], ['capital'])
        self.assertEqual(response['results'][0]['query_term_coverage'], 1)
        self.assertAlmostEqual(response['results'][0]['cosine_similarity'], .2)


if __name__ == '__main__':
    unittest.main()
