"""Check coverage ranking without using evaluation answer labels."""

import math
import unittest

from search import SearchEngine, query_term_coverage


def example_engine(ranking_mode='coverage'):
    engine = SearchEngine.__new__(SearchEngine)
    engine.tf_mode = 'log'
    engine.ranking_mode = ranking_mode
    engine.country_aware = False
    engine.omit_country_terms = False
    engine.idf_values = {'nepal': 1, 'capital': 1, 'common': 0}
    engine.vectors = [
        {'passage_id': 1, 'weights': {'nepal': .8, 'arts': .6}},
        {'passage_id': 2, 'weights': {'nepal': .3, 'capital': .3,
                                    'geography': math.sqrt(.82)}},
    ]
    engine.passage_terms = {1: {'nepal', 'arts', 'common'},
                            2: {'nepal', 'capital', 'geography', 'common'}}
    engine.passages = {1: {'passage_id': 1, 'text': 'Nepal Academy'},
                       2: {'passage_id': 2, 'text': 'The capital of Nepal is Kathmandu.'}}
    return engine


class QueryCoverageTests(unittest.TestCase):
    def test_coverage_is_unique_term_presence(self):
        self.assertEqual(query_term_coverage(['nepal', 'nepal', 'capital'], {'nepal'}), .5)
        self.assertEqual(query_term_coverage({'nepal', 'capital'}, {'nepal', 'capital'}), 1)
        self.assertEqual(query_term_coverage({'nepal'}, {'other'}), 0)
        self.assertEqual(query_term_coverage([], {'nepal'}), 0)

    def test_coverage_can_reverse_a_one_term_cosine_winner(self):
        plain = example_engine('cosine').search('capital Nepal')['results']
        weighted = example_engine().search('capital Nepal')['results']
        self.assertEqual([r['passage_id'] for r in plain], [1, 2])
        self.assertEqual([r['passage_id'] for r in weighted], [2, 1])
        plain_by_id = {r['passage_id']: r for r in plain}
        for result in weighted:
            self.assertEqual(result['cosine_similarity'], plain_by_id[result['passage_id']]['score'])
            self.assertEqual(result['score'], result['cosine_similarity'] * result['query_term_coverage'])

    def test_unknown_terms_do_not_inflate_denominator(self):
        engine = example_engine()
        response = engine.search('capital Nepal zzzunseen987')
        self.assertEqual(response['known_query_terms'], ['capital', 'nepal'])
        self.assertEqual(response['ignored_terms'], ['zzzunseen987'])
        self.assertEqual(response['results'], engine.search('capital Nepal')['results'])

    def test_repeated_terms_do_not_inflate_coverage(self):
        response = example_engine().search('Nepal Nepal Nepal capital')
        by_id = {r['passage_id']: r for r in response['results']}
        self.assertEqual(by_id[1]['query_term_coverage'], .5)
        self.assertEqual(by_id[2]['query_term_coverage'], 1)

    def test_zero_idf_terms_use_saved_term_presence(self):
        response = example_engine().search('Nepal capital common')
        by_id = {r['passage_id']: r for r in response['results']}
        self.assertEqual(by_id[1]['query_term_coverage'], 2/3)
        self.assertEqual(by_id[2]['query_term_coverage'], 1)

    def test_empty_unknown_and_zero_weight_queries_have_no_results(self):
        for query in ('', 'the and is', 'zzzunseen987', 'common'):
            with self.subTest(query=query):
                self.assertEqual(example_engine().search(query)['results'], [])

    def test_ties_are_deterministic_and_top_k_is_respected(self):
        engine = example_engine()
        for vector in engine.vectors:
            vector['weights'] = {'nepal': 1}
        engine.vectors.reverse()
        self.assertEqual(engine.search('Nepal', top_k=1)['results'][0]['passage_id'], 1)
        self.assertEqual(len(engine.search('Nepal', top_k=1)['results']), 1)

    def test_invalid_ranking_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            SearchEngine(ranking_mode='unknown')


if __name__ == '__main__':
    unittest.main()
