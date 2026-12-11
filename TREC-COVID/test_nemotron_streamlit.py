"""Recorded-ranking UI replay and injected free-service failures; no paid calls."""
import contextlib
import copy
import gc
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch,Mock

import streamlit as st
from streamlit.testing.v1 import AppTest
from test_ui_helpers import baseline_app

from nemotron_free_client import NemotronFreeClient,FreeServiceUnavailable,MODEL
from streamlit_ettin68_engine import Ettin68StreamlitSearch
from streamlit_nemotron_engine import LABELS,PREVIOUS_LABELS

ROOT=Path(__file__).resolve().parent


def fixture(qid):
    p=ROOT/'results/ndcg_improvement'
    record=json.loads((p/f'nemotron_single_full_v1/queries/{qid}.json').read_text())
    payload=json.loads((p/'candidate_pools.json').read_text())
    lexical={d:i for i,(d,_) in enumerate(payload['pools']['new_lexical100'][qid],1)}
    rows=[dict(document_id=d,title=payload['papers'][d]['title'],text=payload['papers'][d]['text'],
               rank=i,score=s,bm25_rank=lexical[d],bm25_score=0.0)
          for i,(d,s) in enumerate(zip(record['baseline_ids'],record['baseline_scores']),1)]
    base=dict(query=record['query'],model='ettin68_fusion75',results=rows,score_label='Weighted RRF score',
              candidate_count=100,paper_store='postgres',index_source='postgres',bm25_backend='multifield',
              comparison_requested=False,request_latency_seconds=.1,rerank_latency_seconds=.05)
    return base,record['ranking_ids']


def response(body,original,expected,invalid=False):
    data=json.loads(body['messages'][1]['content'])
    labels=dict(zip([p['document_id'] for p in original],[p['id'] for p in data['papers']]))
    ranked=[labels[d] for d in expected[:20]]
    if invalid:ranked[-1]=ranked[0]
    return dict(model=MODEL,provider='Offline replay',usage={'cost':0},
                choices=[dict(finish_reason='stop',message=dict(content=json.dumps({'ranking':ranked})))])


class ClientPolicyChecks(unittest.TestCase):
    def test_corrective_retry_then_whole_query_fallback(self):
        base,expected=fixture('9');client=NemotronFreeClient()
        bodies=[]
        def send(key,opener,body):
            bodies.append(body)
            self.assertEqual(body['provider']['max_price'],{'prompt':0,'completion':0})
            self.assertFalse(body['provider']['allow_fallbacks'])
            return response(body,base['results'],expected,invalid=len(bodies)==1)
        with patch.object(client,'_preflight',return_value=('fake',None,10)),patch.object(client,'_send',side_effect=send):
            result=client.rerank('Arbitrary live query',base['results'])
        self.assertEqual(result['ranking_ids'],expected)
        self.assertEqual(result['trace']['api_calls'],2);self.assertTrue(result['trace']['retried'])
        self.assertFalse(result['trace']['fallback'])
        self.assertEqual(len(bodies[1]['messages']),4)
        bodies.clear()
        with patch.object(client,'_preflight',return_value=('fake',None,10)),patch.object(client,'_send',side_effect=lambda k,o,b:response(b,base['results'],expected,True)) as call:
            result=client.rerank('Another query',base['results'])
        self.assertEqual(call.call_count,2);self.assertTrue(result['trace']['fallback'])
        self.assertEqual(result['ranking_ids'],[p['document_id'] for p in base['results']])

    def test_quota_and_price_preflight_prevent_inference(self):
        base,_=fixture('9')
        for price,remaining in [('0',1),('0.1',50)]:
            client=NemotronFreeClient();opener=Mock()
            raw=json.dumps({'data':[dict(id=MODEL,pricing={'prompt':price,'completion':'0'},supported_parameters=['structured_outputs'])]})
            opener.open.return_value=contextlib.closing(io.StringIO(raw))
            with patch('urllib.request.build_opener',return_value=opener),patch('nemotron_free_client.load_key',return_value='fake'),patch('nemotron_free_client.check_key',return_value={'free_model_daily_requests':{'remaining':remaining}}),patch.object(client,'_send') as send:
                result=client.rerank('Any query',base['results'])
            send.assert_not_called();self.assertTrue(result['trace']['fallback'])
            self.assertEqual(result['trace']['api_calls'],0)

    def test_transport_and_unexpected_model_or_cost_never_silently_pass(self):
        base,_=fixture('9');client=NemotronFreeClient()
        with patch.object(client,'_preflight',return_value=('fake',None,10)),patch.object(client,'_send',side_effect=FreeServiceUnavailable('Free endpoint HTTP429')) as send:
            result=client.rerank('Any query',base['results'])
        self.assertTrue(result['trace']['fallback']);self.assertEqual(send.call_count,1)
        for model,cost in [(MODEL,1),('different/model',0)]:
            opener=Mock();opener.open.return_value=contextlib.closing(io.StringIO(json.dumps({'model':model,'usage':{'cost':cost}})))
            with self.assertRaises(FreeServiceUnavailable):client._send('not-a-real-key',opener,{})


class InterfaceReplay(unittest.TestCase):
    def test_ui_compare_recovery_fallback_and_preserved_options(self):
        fixtures={q:fixture(q) for q in ['1','3','9']}
        by_query={b['query']:(b,e) for b,e in fixtures.values()}
        calls=[];base_calls=[];mode={'invalid':0,'quota':False}

        def base_search(engine,name,query,top_k,compare):
            base_calls.append(name)
            base=copy.deepcopy(by_query[query][0]);base['results']=base['results'][:top_k]
            return base

        def preflight(client):
            if mode['quota']:raise FreeServiceUnavailable('Not enough free quota for a reserved retry.')
            return 'fake',None,20

        def send(client,key,opener,body):
            calls.append(body)
            b,e=by_query[json.loads(body['messages'][1]['content'])['query']]
            invalid=mode['invalid']>0
            mode['invalid']=max(0,mode['invalid']-1)
            return response(body,b['results'],e,invalid)

        ready=dict(status='ready',performed=False,preparation_seconds=0,extra_warmup_seconds=0)
        with patch.object(Ettin68StreamlitSearch,'_ettin68_search',base_search),patch.object(Ettin68StreamlitSearch,'prepare',return_value=ready),patch.object(NemotronFreeClient,'_preflight',preflight),patch.object(NemotronFreeClient,'_send',send):
            app=baseline_app(str(ROOT/'app_lab.py'),default_timeout=120).run()
            try:
                self.assertEqual(app.selectbox(key='trec_model').value,'Original TF-IDF')
                self.assertEqual(list(LABELS)[:len(PREVIOUS_LABELS)],list(PREVIOUS_LABELS))
                app.selectbox(key='trec_model').select('Ettin-68M + BM25 + Nemotron (free)').run()
                self.assertFalse(calls);self.assertFalse(app.exception)
                observations=[]
                for q,count,compare,invalid in [('9',5,False,0),('1',20,True,1),('3',10,True,2)]:
                    mode.update(invalid=invalid,quota=False)
                    b,expected=fixtures[q];before=len(calls);before_base=len(base_calls)
                    app.text_area[0].set_value(b['query']);app.selectbox(key='trec_count').select(count)
                    app.checkbox(key='compare_versions').set_value(compare);app.button[0].click().run()
                    self.assertFalse(app.exception);self.assertFalse(app.error)
                    result=app.session_state['trec_result'];self.assertEqual(result['model'],'nemotron')
                    self.assertEqual(len(base_calls)-before_base,1)
                    self.assertEqual(len(calls)-before,1 if invalid==0 else 2)
                    fallback=invalid==2
                    wanted=b['results'][:count] if fallback else [next(p for p in b['results'] if p['document_id']==d) for d in expected[:count]]
                    self.assertEqual([p['document_id'] for p in result['results']],[p['document_id'] for p in wanted])
                    self.assertEqual(result['nemotron_trace']['fallback'],fallback)
                    if compare:
                        self.assertEqual(set(result['comparisons']),{'ettin68_fusion75','nemotron'})
                        self.assertEqual(result['comparisons']['ettin68_fusion75']['results'],b['results'][:count])
                    if fallback:self.assertTrue(any('original Ettin-68M/BM25' in w.value for w in app.warning))
                    else:self.assertTrue(all(p['score'] is None and p['score_kind']=='rank_only' for p in result['results']))
                    observations.append(dict(query_id=q,count=count,compare=compare,fallback=fallback,ids_match_saved=True))
                mode.update(invalid=0,quota=True);before=len(calls)
                app.button[0].click().run();self.assertFalse(app.exception);self.assertEqual(len(calls),before)
                self.assertTrue(app.session_state['trec_result']['nemotron_trace']['fallback'])
                app.selectbox(key='trec_model').select('Ettin-68M + BM25 fusion (75% / 25%)')
                app.checkbox(key='compare_versions').set_value(False);app.button[0].click().run()
                self.assertFalse(app.exception);self.assertEqual(len(calls),before)
                self.assertEqual(app.session_state['trec_result']['model'],'ettin68_fusion75')
                (ROOT/'results/nemotron_streamlit/ui_replay_verification.json').write_text(json.dumps(dict(
                    status='passed',source='Offline HTTP replay, real UI/adapter/base-response processing',cases=observations,
                    compare_shares_one_base_search=True,zero_API_on_prepare_or_legacy=True,free_quota_fallback_checked=True),indent=2)+'\n')
            finally:
                st.cache_resource.clear();gc.collect()


if __name__=='__main__':unittest.main()
