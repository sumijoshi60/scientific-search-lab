"""Check query-derived country scope without evaluation country labels."""

import math
import unittest

from search import SearchEngine, detect_countries


def example_engine(country_aware=True):
    engine = SearchEngine.__new__(SearchEngine)
    engine.tf_mode = 'log'
    engine.ranking_mode = 'coverage'
    engine.country_aware = country_aware
    engine.omit_country_terms = False
    engine.country_names = ['Nepal', 'Canada', 'India', 'Indonesia', 'Japan']
    engine.idf_values = {'capital': 1, 'nepal': 1, 'canada': 1}
    engine.vectors = [
        {'passage_id': 1, 'weights': {'capital': .2, 'nepal': .2, 'other': math.sqrt(.92)}},
        {'passage_id': 2, 'weights': {'capital': .7, 'nepal': .7, 'other': math.sqrt(.02)}},
        {'passage_id': 3, 'weights': {'nepal': 1}},
    ]
    engine.passages = {
        1: {'passage_id': 1, 'country': 'Nepal', 'text': 'Nepal capital paragraph'},
        2: {'passage_id': 2, 'country': 'Canada', 'text': 'Canada paragraph mentioning Nepal'},
        3: {'passage_id': 3, 'country': 'Nepal', 'text': 'Another Nepal paragraph'},
    }
    engine.passage_terms = {1: {'capital', 'nepal', 'other'},
                            2: {'capital', 'nepal', 'other'}, 3: {'nepal'}}
    return engine


class CountryAwareTests(unittest.TestCase):
    def test_detection_uses_whole_words_not_substrings_or_demonyms(self):
        names = ['India', 'Indonesia', 'Canada', 'Switzerland']
        self.assertEqual(detect_countries('Indonesia', names), ['Indonesia'])
        self.assertEqual(detect_countries('Indian Canadian Swiss', names), [])

    def test_detection_handles_case_possessives_and_multiword_names(self):
        names = ['Japan', 'United States', 'South Korea']
        self.assertEqual(detect_countries("JAPAN’S capital", names), ['Japan'])
        self.assertEqual(detect_countries("the United States' government", names), ['United States'])
        self.assertEqual(detect_countries('South Korea and Japan', names), ['Japan', 'South Korea'])
        self.assertEqual(detect_countries('United Stateside', names), [])

    def test_repeated_country_mentions_still_filter_one_country(self):
        response = example_engine().search("Nepal Nepal's capital")
        self.assertEqual(response['retrieval_scope']['detected_countries'], ['Nepal'])
        self.assertEqual(response['retrieval_scope']['mode'], 'country')
        self.assertTrue(all(r['country'] == 'Nepal' for r in response['results']))

    def test_country_filter_preserves_scores_and_relative_order(self):
        global_run = example_engine(False).search('capital Nepal', 3)
        filtered = example_engine().search('capital Nepal', 3)
        self.assertEqual(global_run['results'][0]['country'], 'Canada')
        expected = [r for r in global_run['results'] if r['country'] == 'Nepal']
        self.assertEqual([r['passage_id'] for r in filtered['results']], [r['passage_id'] for r in expected])
        for actual, previous in zip(filtered['results'], expected):
            for key in ('score', 'cosine_similarity', 'query_term_coverage', 'matched_query_terms'):
                self.assertEqual(actual[key], previous[key])
        self.assertEqual(filtered['searched_passages'], 2)
        self.assertEqual(filtered['indexed_passages'], 3)

    def test_multiple_countries_fall_back_to_global(self):
        response = example_engine().search('capital of Nepal and Canada')
        original = example_engine(False).search('capital of Nepal and Canada')
        self.assertEqual(response['results'], original['results'])
        self.assertEqual(response['retrieval_scope']['reason'], 'multiple_country_names')
        self.assertIsNone(response['retrieval_scope']['selected_country'])

    def test_no_country_and_adjectives_fall_back_to_global(self):
        for query in ('capital', 'Canadian capital', 'Mount Everest'):
            response = example_engine().search(query)
            original = example_engine(False).search(query)
            self.assertEqual(response['results'], original['results'])
            self.assertEqual(response['retrieval_scope']['reason'], 'no_explicit_country_name')

    def test_known_country_without_indexed_passages_does_not_search_elsewhere(self):
        response = example_engine().search('capital of India')
        self.assertEqual(response['results'], [])
        self.assertEqual(response['retrieval_scope']['mode'], 'unavailable')
        self.assertEqual(response['searched_passages'], 0)
        self.assertIn('India is not indexed', response['message'])

    def test_no_country_match_score_does_not_trigger_global_retry(self):
        response = example_engine().search('Canada')
        self.assertEqual(response['results'], [])
        self.assertEqual(response['retrieval_scope']['mode'], 'country')
        self.assertEqual(response['searched_passages'], 1)

    def test_empty_query_has_no_results(self):
        response = example_engine().search('')
        self.assertEqual(response['results'], [])
        self.assertEqual(response['retrieval_scope']['mode'], 'global')


if __name__ == '__main__':
    unittest.main()
