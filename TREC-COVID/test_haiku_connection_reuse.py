"""Offline cache/transport checks and all50 recorded-ranking equivalence."""
import copy
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import Mock,MagicMock,patch

from haiku_live_client import HaikuLiveClient,HaikuUnavailable,MODEL
from evaluation_support import read_inputs,library_metrics

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/haiku_connection_reuse_v1'


def legacy_module():
    spec=importlib.util.spec_from_file_location('haiku_transport_before',OUT/'previous/haiku_live_client.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


class CacheChecks(unittest.TestCase):
    def test_success_cached_expiry_and_key_rotation(self):
        client=HaikuLiveClient();now=[100.];key=['first-test-key']
        try:
            with patch('haiku_live_client.load_key',side_effect=lambda:key[0]),patch('haiku_live_client.monotonic',side_effect=lambda:now[0]),\
                 patch.object(client,'_http',return_value={'id':MODEL}) as http:
                _,first=client._preflight();self.assertFalse(client.last_access_cached)
                now[0]=101;self.assertIs(client._preflight()[1],first);self.assertTrue(client.last_access_cached)
                self.assertEqual(http.call_count,1)
                now[0]=401;self.assertIs(client._preflight()[1],first);self.assertFalse(client.last_access_cached)
                self.assertEqual(http.call_count,2)
                key[0]='changed-test-key';self.assertIsNot(client._preflight()[1],first)
                self.assertEqual(http.call_count,3)
            self.assertEqual(client.reserved,0)
        finally:client.close()

    def test_headers_bytes_no_redirect_no_retry_and_auth_invalidates(self):
        client=HaikuLiveClient();session=Mock();response=MagicMock();response.status_code=200
        response.__enter__.return_value=response
        response.json.return_value={'ok':True};session.request.return_value=response
        body={'query':'COVID café','papers':['a','b']}
        client._request('test-key',session,'/v1/messages/count_tokens',body)
        kwargs=session.request.call_args.kwargs
        self.assertEqual(kwargs['data'],json.dumps(body,ensure_ascii=False).encode())
        self.assertFalse(kwargs['allow_redirects']);self.assertEqual(kwargs['timeout'],60)
        self.assertEqual(kwargs['headers']['Authorization'],'Bearer test-key')
        for status in [302,401,403]:
            client.access_until=999999;response.status_code=status
            with self.assertRaises(HaikuUnavailable):client._request('test-key',session,'/v1/messages',body)
            if status in [401,403]:self.assertEqual(client.access_until,0)
        session=client._session_for('test-key')
        self.assertEqual(session.get_adapter('https://').max_retries.total,0)
        self.assertTrue(session.verify);client.close()

    def test_unsuccessful_checks_never_cached_and_missing_key_clears(self):
        client=HaikuLiveClient()
        try:
            with patch('haiku_live_client.load_key',return_value='test'),patch.object(client,'_http',return_value={'id':'other'}) as http:
                for _ in range(2):
                    with self.assertRaises(HaikuUnavailable):client._preflight()
                self.assertEqual(http.call_count,2);self.assertEqual(client.access_until,0)
            with patch('haiku_live_client.load_key',side_effect=FileNotFoundError):
                with self.assertRaises(HaikuUnavailable):client._preflight()
            self.assertIsNone(client.session)
        finally:client.close()


class All50Equivalence(unittest.TestCase):
    def test_request_bytes_recorded_order_and_metrics_unchanged(self):
        legacy=legacy_module();old_client=legacy.HaikuLiveClient();new_client=HaikuLiveClient()
        folder=ROOT/'results/ndcg_improvement/minilm_haiku_relevance_prompt_full_v1'
        runs={'before':{},'after':{}};observations=[]
        try:
            for i in range(1,51):
                q=str(i);fixture=json.loads((folder/'fixtures'/(q+'.json')).read_text())
                record=json.loads((folder/'queries'/(q+'.json')).read_text());bodies={}
                for name,client in [('before',old_client),('after',new_client)]:
                    captured=[]
                    def request(key,session,path,body):
                        captured.append((path,json.dumps(body,ensure_ascii=False).encode()))
                        if path.endswith('count_tokens'):return {'input_tokens':10000}
                        data=json.loads(body['messages'][0]['content'])
                        labels=dict(zip([p['document_id'] for p in fixture['papers'][:20]],[p['id'] for p in data['papers']]))
                        response=json.loads((folder/'responses'/(q+'_1.json')).read_text())
                        response['content']=[dict(type='text',text=json.dumps({'ranking':[labels[d] for d in record['ranking_ids'][:20]]}))]
                        return response
                    with patch.object(client,'_preflight',return_value=('fixture-key',None)),patch.object(client,'_request',side_effect=request):
                        result=client.rerank(fixture['query'],fixture['papers'])
                    self.assertFalse(result['trace']['fallback']);self.assertEqual(result['ranking_ids'],record['ranking_ids'])
                    runs[name][q]=result['ranking_ids'];bodies[name]=captured
                self.assertEqual(bodies['before'],bodies['after']);observations.append(q)
            _,judgments,_=read_inputs();a=library_metrics(judgments,runs['before']);b=library_metrics(judgments,runs['after'])
            self.assertEqual(a,b)
            (OUT/'replay_verification.json').write_text(json.dumps(dict(status='passed',queries=len(observations),
                API_payload_bytes_identical=True,recorded_paper_orders_identical=True,per_query_and_macro_metrics_identical=True,
                metrics=b[1],paid_calls=0),indent=2)+'\n')
        finally:new_client.close()


if __name__=='__main__':unittest.main()
