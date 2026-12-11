"""The optional fast backend must preserve results and keep mode caches separate."""
import csv
import json
from pathlib import Path
import unittest
from streamlit.testing.v1 import AppTest

ROOT=Path(__file__).resolve().parent

class InvertedAppChecks(unittest.TestCase):
    def test_backend_switches_comparison_and_display_count(self):
        app=AppTest.from_file(str(ROOT/'app_lab.py'),default_timeout=180).run()
        qs={q['_id']:q['text'] for q in json.loads((ROOT/'results/semantic_hybrid/queries.json').read_text())}
        with (ROOT/'results/tinybert_rerank/reranked/rankings.tsv').open() as f:
            rows=list(csv.DictReader(f,delimiter='\t'))
        app.selectbox(key='trec_model').select('Hybrid + TinyBERT')
        app.selectbox(key='trec_count').select(10)
        app.text_area[0].set_value(qs['46'])
        cases=[(True,False,False),(True,False,True),(False,False,False),
               (True,False,False),(True,True,None),(True,False,True)]
        for fast,compare,cached in cases:
            app.checkbox(key='use_inverted_bm25').set_value(fast)
            app.checkbox(key='compare_versions').set_value(compare)
            app.button[0].click().run()
            self.assertFalse(app.exception);self.assertFalse(app.error)
            result=app.session_state['trec_result']
            self.assertEqual(result['bm25_backend'],'inverted' if fast and not compare else 'original')
            self.assertEqual(result['comparison_requested'],compare)
            self.assertEqual('comparisons' in result,compare)
            self.assertEqual(result['hybrid_candidate_count'],100)
            if cached is not None:self.assertEqual(result['cached_measurements'],cached)
            expected=[r for r in rows if r['query_id']=='46'][:10]
            self.assertEqual([r['document_id'] for r in result['results']],[r['document_id'] for r in expected])
            self.assertEqual([r['score'] for r in result['results']],[float(r['score']) for r in expected])
        app.selectbox(key='trec_count').select(20)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        result=app.session_state['trec_result']
        self.assertEqual(len(result['results']),20)
        self.assertEqual(len(result['rank_movements']),100)
        self.assertTrue(result['cached_measurements'])
        app.text_area[0].set_value('   ')
        app.button[0].click().run()
        self.assertTrue(app.warning);self.assertNotIn('trec_result',app.session_state)

if __name__=='__main__':unittest.main()
