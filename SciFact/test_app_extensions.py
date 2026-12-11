"""Exercise real extension searches through Streamlit against frozen dev rankings."""
import csv
import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/optional_extensions_dev'

class ExtensionScreenChecks(unittest.TestCase):
    def test_switch_methods_and_render_saved_results(self):
        query=next(q['text'] for q in map(json.loads,(OUT/'queries.jsonl').read_text().splitlines()) if q['query_id']=='174')
        app=AppTest.from_file(str(ROOT/'app_improved.py'),default_timeout=120).run()
        self.assertEqual(app.selectbox(key='search_version').value,'Improved — log TF + stemming')
        app.text_area[0].set_value(query)
        app.selectbox(key='result_count').select(10)
        for label,name,score_label in [('BM25','bm25','BM25 score'),('BM25 + feedback','bm25_feedback','Weighted BM25 score'),('Hybrid — BM25 + semantic','hybrid','RRF score'),('Hybrid + TinyBERT','tinybert','Raw TinyBERT logit')]:
            with self.subTest(method=name):
                app.selectbox(key='search_version').select(label)
                app.button[0].click().run()
                self.assertFalse(app.exception)
                self.assertFalse(app.error)
                result=app.session_state['search_result']
                with (OUT/name/'rankings.tsv').open() as f:
                    expected=[r for r in csv.DictReader(f,delimiter='\t') if r['query_id']=='174'][:10]
                self.assertEqual([r['document_id'] for r in result['results']],[r['document_id'] for r in expected])
                self.assertEqual(result['display_model'],label)
                self.assertTrue(any(score_label in c.value for c in app.caption))
                if name=='bm25_feedback':self.assertTrue(any(e.label=='Words added by feedback' for e in app.expander))
                if name=='tinybert':
                    self.assertLess(result['results'][0]['score'],0)
                    self.assertEqual(result['results'][0]['hybrid_rank'],12)
                    self.assertTrue(any('hybrid rank 12 → current rank 1' in c.value for c in app.caption))
        # A failed new search must not leave the preceding successful results visible.
        app.selectbox(key='search_version').select('Hybrid — BM25 + semantic')
        with patch('streamlit_extensions.PersistentExtensions.search',side_effect=subprocess.CalledProcessError(1,['worker'])):
            app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertTrue(app.error)
        self.assertNotIn('search_result',app.session_state)

if __name__=='__main__':unittest.main()
