"""Readiness is serialized, retryable and never retains practice rankings."""
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest
from streamlit_inverted_engine import InvertedSearch
from streamlit_warm_engine import WarmSearch,LOAD_QUERY,PRACTICE_QUERY
from streamlit_database_index_engine import DatabaseIndexSearch

ROOT=Path(__file__).resolve().parent

class ReadinessChecks(unittest.TestCase):
    def test_shared_preparation_and_invalidation(self):
        engine=WarmSearch();generation=[1];calls=[];comparison_cache=object()
        engine.tinybert_cache=comparison_cache
        def search(self,name,query,top_k,use_inverted):
            calls.append(query)
            self.semantic_cache=self.normal_tinybert_result={'query':query}
            self.semantic_cache_key=self.normal_tinybert_key=query
            return {}
        try:
            with patch.object(engine,'_readiness_key',side_effect=lambda *a:('resource',generation[0])),patch.object(InvertedSearch,'normal_search',search):
                with ThreadPoolExecutor(max_workers=4) as pool:reports=list(pool.map(lambda _:engine.prepare('tinybert'),range(8)))
                self.assertEqual(calls,[LOAD_QUERY,PRACTICE_QUERY])
                self.assertEqual(sum(r['performed'] for r in reports),1)
                self.assertIsNone(engine.semantic_cache);self.assertIsNone(engine.normal_tinybert_result)
                self.assertIs(engine.tinybert_cache,comparison_cache)
                generation[0]+=1
                self.assertTrue(engine.prepare('tinybert')['performed'])
                self.assertEqual(len(calls),4)
        finally:engine.close()

    def test_failure_clears_practice_state_and_can_retry(self):
        engine=WarmSearch();calls=[]
        def fail(self,name,query,top_k,use_inverted):
            self.normal_tinybert_result={'query':query};calls.append(query)
            if len(calls)==2:raise ValueError('Simulated warm-up failure')
            return {}
        try:
            with patch.object(engine,'_readiness_key',return_value=('resources',1)),patch.object(InvertedSearch,'normal_search',fail):
                with self.assertRaisesRegex(ValueError,'Simulated'):engine.prepare('tinybert')
                self.assertFalse(engine.prepared);self.assertIsNone(engine.normal_tinybert_result)
                self.assertTrue(engine.prepare('tinybert')['performed'])
                self.assertEqual(len(calls),4)
        finally:engine.close()

class WarmupInterfaceChecks(unittest.TestCase):
    def test_ready_precedes_real_search_and_worker_restart_reprepares(self):
        import streamlit as st
        st.cache_resource.clear()
        engines=[];original_init=WarmSearch.__init__
        def capture(self):original_init(self);engines.append(self)
        with patch.object(WarmSearch,'__init__',capture):
            app=AppTest.from_file(str(ROOT/'app_lab.py'),default_timeout=180).run()
            app.selectbox(key='trec_model').select('Hybrid + TinyBERT').run()
            self.assertFalse(app.exception);self.assertFalse(app.error)
            preparation=app.session_state['trec_preparation']
            self.assertTrue(preparation['performed']);self.assertEqual(preparation['internal_requests'],2)
            self.assertTrue(any(s.value.startswith('Ready') for s in app.success))
            self.assertNotIn('trec_result',app.session_state)
            engine=engines[0]
            self.assertIsNone(engine.normal_tinybert_result);self.assertIsNone(engine.semantic_cache)
            # Even the exact internal practice query must perform a fresh real search.
            app.text_area[0].set_value(PRACTICE_QUERY);app.button[0].click().run()
            self.assertFalse(app.exception);self.assertFalse(app.error)
            self.assertFalse(app.session_state['trec_result']['cached_measurements'])
            queries=json.loads((ROOT/'results/semantic_hybrid/queries.json').read_text())
            q=next(q for q in queries if q['_id']=='1')
            app.text_area[0].set_value(q['text']);app.selectbox(key='trec_count').select(20)
            app.button[0].click().run()
            self.assertFalse(app.exception);self.assertFalse(app.error)
            result=app.session_state['trec_result']
            with (ROOT/'results/tinybert_rerank/reranked/rankings.tsv').open() as f:
                expected=[r for r in csv.DictReader(f,delimiter='\t') if r['query_id']=='1'][:20]
            self.assertEqual([r['document_id'] for r in result['results']],[r['document_id'] for r in expected])
            self.assertEqual([r['score'] for r in result['results']],[float(r['score']) for r in expected])
            self.assertFalse(app.session_state['trec_preparation']['performed'])
            self.assertEqual(len(result['rank_movements']),100)
            app.button[0].click().run();self.assertTrue(app.session_state['trec_result']['cached_measurements'])
            old=engine.neural.stats()['pid'];engine.neural.close()
            app.run()
            self.assertFalse(app.exception);self.assertFalse(app.error)
            self.assertTrue(app.session_state['trec_preparation']['performed'])
            self.assertNotEqual(old,engine.neural.stats()['pid'])
            self.assertEqual(engine.model_loads,dict(postgres_bm25_inverted=1))
            engine.close()

    def test_failed_preparation_does_not_claim_ready(self):
        app=AppTest.from_file(str(ROOT/'app_lab.py'),default_timeout=180).run()
        with patch.object(DatabaseIndexSearch,'prepare',side_effect=ValueError('Simulated preparation failure')):
            app.selectbox(key='trec_model').select('Hybrid retrieval').run()
            self.assertFalse(app.exception);self.assertTrue(app.error)
            self.assertFalse(app.success)
            self.assertEqual(len(app.button),0)
            self.assertNotIn('trec_preparation',app.session_state)

if __name__=='__main__':unittest.main()
