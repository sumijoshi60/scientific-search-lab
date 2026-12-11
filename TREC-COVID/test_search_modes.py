"""Mode separation must remove extra work without changing the selected ranking."""
import csv
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest
from streamlit_search_modes import SearchModes

ROOT=Path(__file__).resolve().parent

def query(qid):
    return next(q['text'] for q in json.loads((ROOT/'results/semantic_hybrid/queries.json').read_text()) if q['_id']==qid)

def expected(folder,qid,count):
    with (ROOT/'results'/folder/'rankings.tsv').open() as f:
        return [r['document_id'] for r in csv.DictReader(f,delimiter='\t') if r['query_id']==qid][:count]

class SearchModeChecks(unittest.TestCase):
    def test_normal_feedback_versions_show_only_selected_results(self):
        app=AppTest.from_file(str(ROOT/'app_lab.py'),default_timeout=180).run()
        cases=[('BM25 + Rocchio-style feedback','bm25_rocchio/expanded'),
               ('Original TF-IDF + Rocchio — exploratory','rocchio/rocchio'),
               ('Filtered Rocchio','rocchio_filtered/filtered')]
        for label,folder in cases:
            app.selectbox(key='trec_model').select(label)
            app.text_area[0].set_value(query('46'))
            app.button[0].click().run()
            self.assertFalse(app.exception);self.assertFalse(app.error)
            result=app.session_state['trec_result']
            self.assertFalse(result['comparison_requested'])
            self.assertNotIn('comparisons',result)
            if result['model']!='bm25_rocchio':
                self.assertNotIn('original_results',result)
            self.assertEqual([d['document_id'] for d in result['results']],expected(folder,'46',5))
            self.assertTrue(any(h.value=='Search results' for h in app.subheader))
            self.assertTrue(any(e.label=='Show feedback words' for e in app.expander))

    def test_normal_skips_feedback_and_mode_caches_remain_separate(self):
        engine=SearchModes()
        try:
            with patch.object(engine,'_search_bm25_feedback',side_effect=AssertionError('Extra feedback ran')) as feedback:
                for qid in ['46','8']:
                    hybrid=engine.search('hybrid',query(qid),10)
                    neural=engine.search('tinybert',query(qid),10)
                    self.assertNotIn('comparisons',hybrid)
                    self.assertNotIn('feedback_trace',neural)
                    self.assertEqual([d['document_id'] for d in hybrid['results']],expected('semantic_hybrid/hybrid',qid,10))
                    self.assertEqual([d['document_id'] for d in neural['results']],expected('tinybert_rerank/reranked',qid,10))
                feedback.assert_not_called()
            with patch.object(engine,'_search_bm25_feedback',wraps=engine._search_bm25_feedback) as feedback:
                compared=engine.search('tinybert',query('8'),10,compare_versions=True)
                feedback.assert_called_once()
            self.assertTrue(compared['comparison_requested'])
            self.assertEqual(set(compared['comparisons']),{'bm25','bm25_rocchio','hybrid','tinybert'})
            self.assertEqual([d['document_id'] for d in compared['results']],[d['document_id'] for d in neural['results']])
            normal=engine.search('tinybert',query('8'),20)
            self.assertFalse(normal['comparison_requested'])
            self.assertNotIn('comparisons',normal)
            self.assertTrue(normal['cached_measurements'])
            self.assertEqual(len(normal['rank_movements']),100)
            self.assertEqual(engine.model_loads['bm25'],1)
            self.assertEqual(engine.neural.stats()['loads'],dict(encoder=1,reranker=1,indexes=dict(trec=1)))
        finally:engine.close()

    def test_normal_is_default_and_comparison_requires_submission(self):
        app=AppTest.from_file(str(ROOT/'app_lab.py'),default_timeout=180).run()
        self.assertFalse(app.checkbox(key='compare_versions').value)
        app.selectbox(key='trec_model').select('Hybrid + TinyBERT')
        app.text_area[0].set_value(query('46'))
        app.button[0].click().run()
        self.assertFalse(app.exception);self.assertFalse(app.error)
        normal=app.session_state['trec_result']
        self.assertFalse(normal['comparison_requested'])
        self.assertNotIn('comparisons',normal)
        self.assertTrue(any(h.value=='Search results' for h in app.subheader))
        self.assertFalse(any(h.value=='BM25 + Rocchio' for h in app.subheader))
        app.checkbox(key='compare_versions').check()
        app.button[0].click().run()
        self.assertFalse(app.exception);self.assertFalse(app.error)
        compared=app.session_state['trec_result']
        self.assertTrue(compared['comparison_requested'])
        self.assertEqual([d['document_id'] for d in compared['results']],[d['document_id'] for d in normal['results']])
        self.assertTrue(any(h.value=='BM25 + Rocchio' for h in app.subheader))
        app.checkbox(key='compare_versions').uncheck()
        app.selectbox(key='trec_count').select(20)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertNotIn('comparisons',app.session_state['trec_result'])
        self.assertEqual(len(app.session_state['trec_result']['results']),20)
        app.text_area[0].set_value('   ')
        app.button[0].click().run()
        self.assertTrue(app.warning)
        self.assertNotIn('trec_result',app.session_state)

if __name__=='__main__':unittest.main()
