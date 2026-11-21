"""Check stem merging, consistent query processing, and isolated retrieval."""
import unittest
from collections import Counter
from normalization import search_tokens, stem_token
from build_stem_index import merge_counts
from build_idf import calculate_idf
from build_tfidf import vectorize
from search import SearchEngine, detect_countries


class StemmingTests(unittest.TestCase):
    def test_inflections_match_but_unrelated_words_do_not(self):
        self.assertEqual(search_tokens('seas connects', 'snowball'), ['sea','connect'])
        self.assertEqual(search_tokens('sea connect', 'snowball'), ['sea','connect'])
        self.assertNotEqual(stem_token('sea'), stem_token('seal'))

    def test_default_tokens_unchanged_and_invalid_mode_rejected(self):
        self.assertEqual(search_tokens("Canada's seas connects"), ['canada','seas','connects'])
        with self.assertRaises(ValueError): search_tokens('sea', 'unknown')

    def test_merge_before_log_tf_and_passage_df(self):
        counts=merge_counts({'sea':2,'seas':3,'connect':1,'connects':2})
        self.assertEqual(counts, {'connect':3,'sea':5})
        vocab,idf=calculate_idf([counts,merge_counts({'seas':1}),{'land':1}])
        self.assertEqual(idf['sea']['document_frequency'],2)
        self.assertEqual(idf['connect']['document_frequency'],1)
        self.assertEqual(merge_counts(Counter(search_tokens('Sea seas seas connects'))),
                         dict(Counter(search_tokens('Sea seas seas connects','snowball'))))

    def test_stemmed_query_retrieves_inflected_passage(self):
        texts={1:'The canal connects two seas.',2:'The canal closes.'}
        counts={pid:dict(Counter(search_tokens(text,'snowball'))) for pid,text in texts.items()}
        _,stats=calculate_idf(list(counts.values()))
        engine=SearchEngine.__new__(SearchEngine)
        engine.tf_mode='log'; engine.ranking_mode='coverage'; engine.country_aware=False
        engine.omit_country_terms=False; engine.normalization='snowball'
        engine.idf_values={t:s['idf'] for t,s in stats.items()}
        engine.passage_terms={pid:set(c) for pid,c in counts.items()}
        engine.passages={pid:{'passage_id':pid,'text':t} for pid,t in texts.items()}
        engine.vectors=[{'passage_id':pid,'weights':vectorize(c,engine.idf_values,'log')[2]} for pid,c in counts.items()]
        result=engine.search('Which sea does the canal connect?')
        self.assertEqual(result['results'][0]['passage_id'],1)
        self.assertEqual(result['results'][0]['query_term_coverage'],1)

    def test_country_detection_uses_unstemmed_names(self):
        self.assertEqual(detect_countries('Which seas border Indonesia?', ['India','Indonesia']),['Indonesia'])
        self.assertEqual(detect_countries('Japanese islands',['Japan']),[])

    def test_stemmed_mode_rejects_wrong_tf_and_invalid_mode(self):
        with self.assertRaisesRegex(ValueError,'requires --tf log'): SearchEngine(normalization='snowball')
        with self.assertRaisesRegex(ValueError,'Normalization'): SearchEngine(normalization='invalid')

if __name__=='__main__': unittest.main()
