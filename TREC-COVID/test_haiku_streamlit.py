"""Replay real recorded rankings through the live client/engine/UI without API charges."""
import copy
import gc
import json
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import Mock,patch

import streamlit as st
from streamlit.testing.v1 import AppTest
from claude_credentials import MODEL
from haiku_relevance_prompt import SYSTEM as CLEARER_PROMPT
from haiku_live_client import HaikuLiveClient,HaikuUnavailable,SESSION_CAP
from streamlit_haiku_engine import HaikuStreamlitSearch,LABELS,PREVIOUS_LABELS,METHOD

ROOT=Path(__file__).resolve().parent
PILOT=ROOT/'resource_pilots/minilm_haiku_pilot_v1'


def fixture(q):
    data=json.loads((PILOT/'candidates.json').read_text())[q]
    record=json.loads((PILOT/'measurements.json').read_text())['queries'][q]
    return dict(query=data['query'],results=data['papers'],ranking_ids=record['minilm_ids'],
                ranking_scores=record['minilm_scores']),record['ranking_ids']


def response(body,papers,expected,invalid=False):
    user=json.loads(body['messages'][0]['content'])
    labels=dict(zip([p['document_id'] for p in papers[:20]],[p['id'] for p in user['papers']]))
    order=[labels[d] for d in expected[:20]]
    if invalid:order[-1]=order[0]
    return dict(model=MODEL,stop_reason='end_turn',content=[dict(type='text',text=json.dumps({'ranking':order}))],
                usage=dict(input_tokens=10000,output_tokens=70))


class ClientPolicy(unittest.TestCase):
    def test_replay_retry_fallback_budget_and_transport(self):
        base,expected=fixture('12');client=HaikuLiveClient();bodies=[]
        def request(key,opener,path,body):
            if path.endswith('count_tokens'):return {'input_tokens':10000}
            bodies.append(body)
            return response(body,base['results'],expected,invalid=len(bodies)==1)
        with patch.object(client,'_preflight',return_value=('fake',None)),patch.object(client,'_request',side_effect=request):
            r=client.rerank('An arbitrary user query',base['results'])
        self.assertEqual(r['ranking_ids'],expected);self.assertTrue(r['trace']['retried'])
        self.assertFalse(r['trace']['fallback']);self.assertEqual(len(bodies),2)
        self.assertEqual(len(bodies[1]['messages']),3)
        self.assertEqual(bodies[0]['thinking'],{'type':'disabled'})
        self.assertEqual(bodies[0]['system'],CLEARER_PROMPT)
        self.assertEqual(r['trace']['prompt_version'],'clearer_relevance_v1')
        self.assertNotIn('temperature',bodies[0]);self.assertEqual(bodies[0]['max_tokens'],1024)
        self.assertEqual(r['ranking_ids'][20:],base['ranking_ids'][20:])
        client.reserved=SESSION_CAP
        with patch.object(client,'_request') as network:
            r=client.rerank('Budget exhausted',base['results'])
        network.assert_not_called();self.assertTrue(r['trace']['fallback'])
        self.assertEqual(r['ranking_ids'],base['ranking_ids'])
        client=HaikuLiveClient()
        def interrupted(key,opener,path,body):
            if path.endswith('count_tokens'):return {'input_tokens':10000}
            raise HaikuUnavailable('Request interrupted')
        with patch.object(client,'_preflight',return_value=('fake',None)),patch.object(client,'_request',side_effect=interrupted):
            r=client.rerank('Interrupted query',base['results'])
        self.assertEqual(r['trace']['api_calls'],1);self.assertIsNone(r['trace']['estimated_cost_usd'])
        self.assertTrue(r['trace']['fallback']);self.assertGreater(client.reserved,0)

    def test_all_five_recorded_rankings_replay(self):
        for q in ['1','12','25','38','50']:
            base,expected=fixture(q);client=HaikuLiveClient()
            def request(key,opener,path,body):
                return {'input_tokens':10000} if path.endswith('count_tokens') else response(body,base['results'],expected)
            with patch.object(client,'_preflight',return_value=('fake',None)),patch.object(client,'_request',side_effect=request):
                r=client.rerank(base['query'],base['results'])
            self.assertEqual(r['ranking_ids'],expected);self.assertFalse(r['trace']['fallback'])

    def test_preparation_reused_and_never_calls_haiku(self):
        engine=HaikuStreamlitSearch();engine.minilm_engine=Mock();engine.haiku_client=Mock()
        try:
            with patch.object(engine,'_ensure_minilm'),patch.object(engine,'_ready_minilm_key',return_value=('ready',123)):
                first=engine.prepare(METHOD);second=engine.prepare(METHOD)
            self.assertTrue(first['performed']);self.assertFalse(second['performed'])
            self.assertEqual(engine.minilm_engine.search.call_count,2);engine.haiku_client.rerank.assert_not_called()
        finally:engine.close()


class InterfaceReplay(unittest.TestCase):
    def test_ui_prepare_normal_compare_retry_fallback_and_old_options(self):
        fixtures={q:fixture(q) for q in ['1','12','50']};by_query={b['query']:(b,e) for b,e in fixtures.values()}
        calls=[];base_calls=[];mode={'invalid':0}
        fake=Mock()
        def search(query,method,top_k):
            base_calls.append((query,method,top_k));return copy.deepcopy(by_query[query][0])
        fake.search.side_effect=search
        def ensure(engine):engine.minilm_engine=fake
        def request(client,key,opener,path,body):
            if path.endswith('count_tokens'):return {'input_tokens':10000}
            calls.append(body);query=json.loads(body['messages'][0]['content'])['query'];base,expected=by_query[query]
            invalid=mode['invalid']>0;mode['invalid']=max(0,mode['invalid']-1)
            return response(body,base['results'],expected,invalid)
        ready=dict(preparation_seconds=0,extra_warmup_seconds=0,performed=False)
        with TemporaryDirectory() as cache_dir,patch('feedback_store.FEEDBACK_PATH',Path(cache_dir)/'feedback.sqlite3'),patch('streamlit_result_cache.CACHE_PATH',Path(cache_dir)/'results.sqlite3'),patch('streamlit_result_cache.CachedSearch._result_revision',return_value='test'),patch.object(HaikuStreamlitSearch,'prepare',return_value=ready),patch.object(HaikuStreamlitSearch,'_ensure_minilm',ensure),\
             patch.object(HaikuLiveClient,'_preflight',return_value=('fake',None)),patch.object(HaikuLiveClient,'_request',request):
            app=AppTest.from_file(str(ROOT/'app_lab.py'),default_timeout=120)
            app.session_state['trec_model']='BM25 + MiniLM + Haiku (top 20)'
            app.run()
            try:
                self.assertEqual(app.selectbox(key='trec_model').value,'BM25 + MiniLM + Haiku (top 20)')
                self.assertFalse(app.checkbox(key='compare_versions').value)
                self.assertFalse(calls);self.assertFalse(base_calls)
                self.assertIn('Original TF-IDF',app.selectbox(key='trec_model').options)
                self.assertEqual(list(LABELS)[:len(PREVIOUS_LABELS)],list(PREVIOUS_LABELS))
                app.selectbox(key='trec_model').select('BM25 + MiniLM + Haiku (top 20)').run()
                self.assertFalse(calls);self.assertFalse(app.exception)
                for q,count,compare,invalid in [('1',5,False,0),('12',20,True,1),('50',10,True,2)]:
                    mode['invalid']=invalid;base,expected=fixtures[q];before=len(calls);before_base=len(base_calls)
                    app.text_area[0].set_value(base['query']);app.selectbox(key='trec_count').select(count)
                    app.checkbox(key='compare_versions').set_value(compare);app.button[0].click().run()
                    self.assertFalse(app.exception);self.assertFalse(app.error)
                    r=app.session_state['trec_result'];fallback=invalid==2
                    self.assertEqual(r['model'],METHOD);self.assertEqual(len(base_calls)-before_base,1)
                    self.assertEqual(len(calls)-before,1 if invalid==0 else 2)
                    wanted=base['ranking_ids'] if fallback else expected
                    self.assertEqual([p['document_id'] for p in r['results']],wanted[:count])
                    self.assertEqual(r['haiku_trace']['fallback'],fallback)
                    if compare:self.assertEqual(set(r['comparisons']),{'minilm',METHOD})
                    if fallback:self.assertTrue(any('original MiniLM ranking' in w.value for w in app.warning))
                    else:self.assertTrue(all(p['score'] is None and p['score_kind']=='rank_only' for p in r['results']))
                    before=len(calls);app.run();self.assertEqual(len(calls),before)
                    if invalid==0:
                        saved=copy.deepcopy(app.session_state['trec_result']['results'])
                        app.button[0].click().run()
                        self.assertFalse(app.exception);self.assertFalse(app.error)
                        self.assertEqual(len(calls),before)
                        hit=app.session_state['trec_result']
                        self.assertTrue(hit['result_cache']['hit']);self.assertEqual(hit['results'],saved)
                        self.assertEqual(hit['result_cache']['current_api_cost_usd'],'0')
                (ROOT/'results/haiku_streamlit_v1/ui_replay_verification.json').write_text(json.dumps(dict(status='passed',
                    normal_compare_retry_fallback=True,no_API_on_prepare_or_rerun=True,prior_options_preserved=True,explicit_original_haiku_no_paid_startup=True))+'\n')
            finally:st.cache_resource.clear();gc.collect()


if __name__=='__main__':unittest.main()
