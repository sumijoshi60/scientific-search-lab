"""Exercise the real Streamlit UI against the frozen50-query experiment."""
import csv
import gc
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import streamlit as st
from streamlit.testing.v1 import AppTest
from test_ui_helpers import baseline_app

from ettin68_quality_search import Ettin68QualitySearch
from streamlit_ettin68_engine import LABELS,PREVIOUS_LABELS

ROOT = Path(__file__).resolve().parent


def expected(method,qid,count):
    path = ROOT/'results/ndcg_improvement/ettin68_full_v1'/method/'rankings.tsv'
    with path.open() as stream:
        return [(r['document_id'],float(r['score'])) for r in csv.DictReader(stream,delimiter='\t')
                if r['query_id']==qid][:count]


class Ettin68InterfaceChecks(unittest.TestCase):
    def test_real_ui_rankings_shared_worker_and_legacy_choices(self):
        calls = []
        original = Ettin68QualitySearch.search

        def counted(engine,*args,**kwargs):
            calls.append(engine)
            return original(engine,*args,**kwargs)

        with patch.object(Ettin68QualitySearch,'search',counted):
            app = baseline_app(str(ROOT/'app_lab.py'),default_timeout=180).run()
            try:
                self.assertFalse(app.exception)
                self.assertEqual(app.selectbox(key='trec_model').value,'Original TF-IDF')
                self.assertEqual(list(LABELS)[:len(PREVIOUS_LABELS)],list(PREVIOUS_LABELS))
                self.assertFalse(calls)  #68M does not load at startup.
                queries = {q['_id']:q['text'] for q in map(json.loads,(ROOT/'data/raw/queries.jsonl').read_text().splitlines())}
                app.selectbox(key='trec_model').select('Ettin-68M').run()
                self.assertFalse(app.exception);self.assertFalse(app.error)
                self.assertEqual(len(calls),2)  #Two warmups, shared by both68M options.
                engine = calls[0]
                pid = engine.worker.stats()['pid']
                cases = [('Ettin-68M','ettin68','33',5,False),
                         ('Ettin-68M + BM25 fusion (75% / 25%)','ettin68_fusion75','8',20,True),
                         ('Ettin-68M','ettin68','18',10,False)]
                observations = []
                for label,method,qid,count,compare in cases:
                    before = len(calls)
                    app.selectbox(key='trec_model').select(label)
                    app.checkbox(key='compare_versions').set_value(compare)
                    app.text_area[0].set_value(queries[qid])
                    app.selectbox(key='trec_count').select(count)
                    app.button[0].click().run()
                    self.assertFalse(app.exception);self.assertFalse(app.error)
                    self.assertEqual(len(calls)-before,1)  #Compare never repeats neural work.
                    self.assertEqual(engine.worker.stats()['pid'],pid)
                    self.assertFalse(app.session_state['trec_preparation']['performed'])
                    result = app.session_state['trec_result']
                    self.assertEqual(result['model'],method)
                    self.assertEqual(result['candidate_count'],100)
                    self.assertEqual(result['paper_store'],'postgres')
                    self.assertEqual(result['index_source'],'postgres')
                    self.assertEqual([(r['document_id'],r['score']) for r in result['results']],expected(method,qid,count))
                    self.assertTrue(all('bm25_rank' in r and 'hybrid_rank' not in r for r in result['results']))
                    self.assertTrue(app.checkbox(key='use_postgres_storage').disabled)
                    self.assertTrue(app.checkbox(key='use_inverted_bm25').disabled)
                    if compare:
                        self.assertEqual(set(result['comparisons']),{'ettin68','ettin68_fusion75'})
                        for key in result['comparisons']:
                            self.assertEqual([(r['document_id'],r['score']) for r in result['comparisons'][key]['results']],expected(key,qid,count))
                        self.assertTrue(any('Ettin-68M + BM25' in h.value for h in app.subheader))
                    else:
                        self.assertNotIn('comparisons',result)
                    observations.append(dict(query_id=qid,method=method,count=count,compare=compare,
                                             saved_ids_and_scores_exact=True,neural_passes=1))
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
                before = len(calls)
                app.selectbox(key='trec_model').select('Original TF-IDF')
                app.text_area[0].set_value(novel)
                app.button[0].click().run()
                self.assertFalse(app.exception);self.assertFalse(app.error)
                self.assertEqual(app.session_state['trec_result']['model'],'baseline')
                self.assertEqual(len(calls),before)
                self.assertFalse(app.checkbox(key='use_postgres_storage').disabled)
                (ROOT/'results/ettin68_streamlit/ui_verification.json').write_text(json.dumps(dict(
                    status='passed',cases=observations,same_worker_reused=True,
                    warmup_shared_between_standalone_and_fusion=True,
                    lazy_load=True,novel_query_empty_query_and_no_matches_checked=True,
                    legacy_baseline_and_options_preserved=True),indent=2)+'\n')
            finally:
                st.cache_resource.clear()
                gc.collect()


if __name__=='__main__':
    unittest.main()
