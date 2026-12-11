"""Check the real UI against frozen Ettin runs and shared resource readiness."""
import csv
import gc
import json
from pathlib import Path
import unittest

import streamlit as st
from streamlit.testing.v1 import AppTest
from test_ui_helpers import baseline_app
from streamlit_ettin_engine import EttinStreamlitSearch,LABELS,LEGACY_LABELS

ROOT = Path(__file__).resolve().parent


def expected(method,qid,count):
    path = ROOT/'results/ndcg_improvement'/(
        'ettin32_full_v1/ettin/rankings.tsv' if method=='ettin' else
        'ettin_fusion_v1/ettin_75/rankings.tsv')
    with path.open() as stream:
        return [(r['document_id'],float(r['score'])) for r in csv.DictReader(stream,delimiter='\t')
                if r['query_id']==qid][:count]


class EttinInterfaceChecks(unittest.TestCase):
    def test_a_shared_preparation_and_worker_restart(self):
        engine = EttinStreamlitSearch()
        try:
            self.assertEqual(list(LABELS)[:len(LEGACY_LABELS)],list(LEGACY_LABELS))
            self.assertTrue(engine.prepare('ettin')['performed'])
            pid = engine.ettin_engine.worker.stats()['pid']
            self.assertFalse(engine.prepare('ettin_fusion75')['performed'])
            self.assertEqual(engine.ettin_engine.worker.stats()['pid'],pid)
            engine.ettin_engine.worker.close()
            self.assertTrue(engine.prepare('ettin_fusion75')['performed'])
            self.assertNotEqual(engine.ettin_engine.worker.stats()['pid'],pid)
        finally:
            engine.close()

    def test_b_real_ui_saved_rankings_compare_and_new_queries(self):
        app = baseline_app(str(ROOT/'app_lab.py'),default_timeout=180).run()
        try:
            self.assertEqual(app.selectbox(key='trec_model').value,'Original TF-IDF')
            queries = {q['_id']:q['text'] for q in map(json.loads,(ROOT/'data/raw/queries.jsonl').read_text().splitlines())}
            cases = [('Ettin-32M','ettin','26',5,False),
                     ('Ettin-32M + BM25 fusion (75% / 25%)','ettin_fusion75','47',20,True),
                     ('Ettin-32M','ettin','46',10,False)]
            for label,method,qid,count,compare in cases:
                app.selectbox(key='trec_model').select(label)
                app.checkbox(key='compare_versions').set_value(compare)
                app.text_area[0].set_value(queries[qid])
                app.selectbox(key='trec_count').select(count)
                app.button[0].click().run()
                self.assertFalse(app.exception)
                self.assertFalse(app.error)
                result = app.session_state['trec_result']
                self.assertEqual(result['model'],method)
                self.assertEqual(result['paper_store'],'postgres')
                self.assertEqual(result['index_source'],'postgres')
                self.assertEqual(result['candidate_count'],100)
                self.assertEqual([(r['document_id'],r['score']) for r in result['results']],expected(method,qid,count))
                self.assertTrue(all('bm25_rank' in r and 'hybrid_rank' not in r for r in result['results']))
                if compare:
                    for m in ['ettin','ettin_fusion75']:
                        self.assertEqual([(r['document_id'],r['score']) for r in result['comparisons'][m]['results']],expected(m,qid,count))
                    self.assertTrue(any('one Ettin scoring pass' in c.value for c in app.caption))
                else:
                    self.assertNotIn('comparisons',result)
                self.assertTrue(app.checkbox(key='use_postgres_storage').disabled)
            self.assertFalse(app.session_state['trec_preparation']['performed'])
            novel = 'coronavirus infection and persistent problems with memory and cognition'
            self.assertNotIn(novel,queries.values())
            app.text_area[0].set_value(novel)
            app.button[0].click().run()
            self.assertFalse(app.exception);self.assertFalse(app.error)
            self.assertTrue(app.session_state['trec_result']['results'])
            app.text_area[0].set_value('zzzxxyynonexistenttoken')
            app.button[0].click().run()
            self.assertFalse(app.exception);self.assertFalse(app.error)
            self.assertFalse(app.session_state['trec_result']['results'])
            app.text_area[0].set_value('   ')
            app.button[0].click().run()
            self.assertTrue(app.warning)
            self.assertNotIn('trec_result',app.session_state)
            app.selectbox(key='trec_model').select('Original TF-IDF')
            app.text_area[0].set_value(novel)
            app.button[0].click().run()
            self.assertFalse(app.exception);self.assertFalse(app.error)
            self.assertEqual(app.session_state['trec_result']['model'],'baseline')
            self.assertFalse(app.checkbox(key='use_postgres_storage').disabled)
        finally:
            st.cache_resource.clear()
            gc.collect()


if __name__=='__main__':unittest.main()
