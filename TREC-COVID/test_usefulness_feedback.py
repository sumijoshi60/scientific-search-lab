"""Stored judgments and feedback-only UI reruns, with search/APIs forbidden."""
import copy
import gc
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock,patch

import streamlit as st
from streamlit.testing.v1 import AppTest
from feedback_store import FeedbackStore

ROOT=Path(__file__).resolve().parent


class StorageTests(unittest.TestCase):
    def test_persist_label_changes_and_suppress_duplicate_clicks(self):
        with TemporaryDirectory() as folder:
            path=Path(folder)/'feedback.sqlite3';store=FeedbackStore(path)
            data=dict(session_id='session1',query="what's relevant?",paper_id='paper-1',label='useful',
                search_model='minilm_haiku',display_model='minilm',displayed_rank=3,result_context='context',cached_result=True)
            self.assertTrue(store.record(**data));self.assertFalse(store.record(**data))
            self.assertEqual(FeedbackStore(path).latest('session1',"what's relevant?"),{'paper-1':'useful'})
            data['label']='not_useful';self.assertTrue(store.record(**data))
            self.assertEqual(store.latest('session1',"what's relevant?"),{'paper-1':'not_useful'})
            with sqlite3.connect(path) as db:
                rows=db.execute('SELECT query,paper_id,label,cached_result FROM usefulness_events ORDER BY id').fetchall()
            self.assertEqual(rows,[("what's relevant?",'paper-1','useful',1),("what's relevant?",'paper-1','not_useful',1)])
            self.assertEqual(store.latest('other-session',"what's relevant?"),{})
            data['label']='invalid'
            with self.assertRaises(ValueError):store.record(**data)


class FeedbackInterface(unittest.TestCase):
    def test_votes_normal_cached_and_compare_keep_results_and_skip_search(self):
        with TemporaryDirectory() as folder:
            dbpath=Path(folder)/'feedback.sqlite3';fake=Mock()
            fake.prepare.return_value=dict(preparation_seconds=0,extra_warmup_seconds=0,performed=False)
            original=json.loads((ROOT/'results/complete_result_cache_v1/first_search.json').read_text())
            def search(name,query,count,compare_versions=False,**kwargs):
                value=copy.deepcopy(original);value.update(query=query.strip(),comparison_requested=compare_versions)
                value['results']=value['results'][:count]
                if compare_versions:
                    base=copy.deepcopy(value['results'])
                    for paper in base:paper['score']=1.;paper.pop('score_kind',None)
                    value['comparisons']={'minilm':dict(results=base,score_label='MiniLM relevance logit'),
                        'minilm_haiku':dict(results=copy.deepcopy(value['results']),score_label=value['score_label'])}
                    value['result_cache']=dict(hit=True,original_request_seconds=4.,current_api_calls=0,current_api_cost_usd='0')
                return value
            fake.search.side_effect=search
            st.cache_resource.clear()
            with patch('feedback_store.FEEDBACK_PATH',dbpath),patch('streamlit_dedup_engine.DedupCachedSearch',return_value=fake):
                app=AppTest.from_file(str(ROOT/'app_lab.py'),default_timeout=60).run()
                try:
                    app.selectbox(key='trec_model').select('BM25 + MiniLM + Haiku (top 20)').run()
                    app.text_area[0].set_value(original['query']);app.button[0].click().run()
                    self.assertFalse(app.exception);self.assertFalse(app.error)
                    snapshot=copy.deepcopy(app.session_state['trec_result']);paper=snapshot['results'][0]
                    searches=fake.search.call_count;prepares=fake.prepare.call_count
                    app.text_area[0].set_value('An unsent different question')
                    next(b for b in app.button if b.label=='Useful').click().run()
                    self.assertFalse(app.exception);self.assertFalse(app.error)
                    self.assertEqual(fake.search.call_count,searches);self.assertEqual(fake.prepare.call_count,prepares)
                    self.assertEqual(app.session_state['trec_result'],snapshot)
                    with sqlite3.connect(dbpath) as db:
                        row=db.execute('SELECT query,paper_id,label,search_model,display_model,displayed_rank FROM usefulness_events').fetchone()
                    self.assertEqual(row,(original['query'],paper['document_id'],'useful','minilm_haiku','minilm_haiku',1))
                    self.assertTrue(next(b for b in app.button if b.label=='Useful').disabled)
                    next(b for b in app.button if b.label=='Not useful').click().run()
                    self.assertEqual(app.session_state['trec_result'],snapshot)
                    app.run()
                    with sqlite3.connect(dbpath) as db:self.assertEqual(db.execute('SELECT COUNT(*) FROM usefulness_events').fetchone()[0],2)
                    self.assertEqual(fake.search.call_count,searches)

                    #Same paper in two columns: unique widget keys, correct model provenance,
                    #shared current usefulness state and a cached search result.
                    app.text_area[0].set_value(original['query']);app.checkbox(key='compare_versions').set_value(True)
                    app.button[0].click().run()
                    self.assertFalse(app.exception);self.assertFalse(app.error)
                    snapshot=copy.deepcopy(app.session_state['trec_result']);searches=fake.search.call_count;prepares=fake.prepare.call_count
                    useful=[b for b in app.button if b.label=='Useful']
                    self.assertEqual(len(useful),10);self.assertNotEqual(useful[0].key,useful[5].key)
                    useful[0].click().run()
                    self.assertFalse(app.exception);self.assertEqual(app.session_state['trec_result'],snapshot)
                    self.assertEqual(fake.search.call_count,searches);self.assertEqual(fake.prepare.call_count,prepares)
                    with sqlite3.connect(dbpath) as db:
                        last=db.execute('SELECT display_model,cached_result,label FROM usefulness_events ORDER BY id DESC LIMIT 1').fetchone()
                    self.assertEqual(last,('minilm',1,'useful'))
                    self.assertTrue([b for b in app.button if b.label=='Useful'][5].disabled)
                    #Failed writes leave the ranking and last saved vote intact.
                    with patch.object(FeedbackStore,'record',side_effect=sqlite3.OperationalError('locked')):
                        [b for b in app.button if b.label=='Not useful'][5].click().run()
                    self.assertFalse(app.exception);self.assertEqual(app.session_state['trec_result'],snapshot)
                    self.assertTrue(any('could not be saved' in w.value for w in app.warning))
                    self.assertEqual(fake.search.call_count,searches);self.assertEqual(fake.prepare.call_count,prepares)
                    with sqlite3.connect(dbpath) as db:self.assertEqual(db.execute('SELECT COUNT(*) FROM usefulness_events').fetchone()[0],3)
                    (ROOT/'results/usefulness_feedback_v1/ui_verification.json').write_text(json.dumps(dict(status='passed',
                        normal_and_compare=True,cached_results_supported=True,actual_displayed_query_and_paper_saved=True,
                        rankings_and_full_result_unchanged=True,no_search_or_preparation_on_feedback=True,
                        write_failure_preserves_vote=True,duplicate_reruns_do_not_record_votes=True,
                        real_SQLite_temporary_store=True,real_search_and_API_calls=0))+'\n')
                finally:st.cache_resource.clear();gc.collect()


if __name__=='__main__':unittest.main()
