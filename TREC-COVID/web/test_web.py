"""Adapter and HTTP-boundary checks. No model loading or paid API requests."""
from copy import deepcopy
import http.client
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest

from server import make_server
from service import BACKEND, LABEL, METHOD, SearchService, RequestError, present_result, source_record
from feedback_store import FeedbackStore


def example_result():
    return dict(query="dexamethasone evidence", model=METHOD, comparison_requested=False,
        request_latency_seconds=1.234, result_cache=dict(hit=False, stored=True),
        haiku_trace=dict(estimated_cost_usd="0.001", api_calls=1, retried=False, fallback=False),
        results=[dict(document_id=f"paper{i}", rank=i, title=f"Paper {i}", text=f"Abstract {i}",
                      score=None, metadata={}) for i in range(1,101)])


class FakeEngine:
    def __init__(self):
        self.result=example_result(); self.calls=[]; self.prepares=[]; self.closed=False; self.fail=False
    def prepare(self, *args, **kwargs): self.prepares.append((args,kwargs))
    def search(self, *args, **kwargs):
        self.calls.append((args,kwargs))
        if self.fail: raise RuntimeError("PRIVATE PROVIDER BODY AND KEY")
        result=deepcopy(self.result); result['query']=args[1].strip(); return result
    def close(self): self.closed=True


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.engine=FakeEngine()
        self.store=FeedbackStore(Path(self.tmp.name)/'feedback.sqlite3')
        self.service=SearchService(lambda:self.engine, self.store); self.session=self.service.session()
    def tearDown(self): self.service.close(); self.tmp.cleanup()

    def test_fixed_settings_and_unchanged_papers(self):
        response=self.service.search(self.session, "  real question  ")
        self.assertEqual(self.engine.calls,[((METHOD,"  real question  ",100),dict(compare_versions=False,use_inverted=True,use_postgres=True))])
        rows=response['result']['papers']
        self.assertEqual([(p['id'],p['rank'],p['score'],p['title'],p['text']) for p in rows],
            [(p['document_id'],p['rank'],p['score'],p['title'],p['text']) for p in self.engine.result['results']])
        self.assertEqual(len(rows),100)

    def test_reading_reopening_and_feedback_do_not_search(self):
        response=self.service.search(self.session,'question')
        for _ in range(3): self.service.bootstrap(self.session)
        self.service.vote(self.session,dict(result_id=response['result']['result_id'],paper_id='paper9',label='useful'))
        self.assertEqual(len(self.engine.calls),1)
        self.assertEqual(self.store.latest(self.session.id,'question'),{'paper9':'useful'})
        self.assertEqual(self.engine.result['results'][8]['rank'],9)

    def test_failed_and_empty_replacement_keep_last_results(self):
        previous=self.service.search(self.session,'question')['result']
        self.engine.fail=True
        with self.assertRaises(RequestError) as error:self.service.search(self.session,'second question')
        self.assertNotIn('PRIVATE',str(error.exception))
        with self.assertRaises(RequestError):self.service.search(self.session,' ')
        self.assertEqual(previous,self.service.bootstrap(self.session)['result'])

    def test_busy_search_does_not_start_second_paid_request(self):
        self.service.gate.acquire()
        try:
            with self.assertRaises(RequestError) as e:self.service.search(self.session,'question')
            self.assertEqual(e.exception.status,409);self.assertEqual(self.engine.calls,[])
        finally:self.service.gate.release()

    def test_session_and_feedback_provenance(self):
        response=self.service.search(self.session,'question'); rid=response['result']['result_id']
        for payload in [dict(result_id=rid,paper_id='foreign',label='useful'),dict(result_id='old',paper_id='paper1',label='useful')]:
            with self.assertRaises(RequestError):self.service.vote(self.session,payload)
        other=self.service.session()
        self.assertIsNone(self.service.bootstrap(other)['result'])
        with self.assertRaises(RequestError):self.service.existing_session(self.session.id,'wrong')

    def test_cache_cost_and_fallback_status_are_honest(self):
        self.engine.result['result_cache']=dict(hit=True,original_request_seconds=8.)
        self.engine.result['haiku_trace']['fallback']=True
        r=self.service.search(self.session,'question')['result']
        self.assertEqual((r['cached'],r['cost_usd'],r['api_calls'],r['fallback']),(True,'0',0,True))

    def test_warmup_uses_existing_unpaid_prepare(self):
        self.service.start();self.service.warm_thread.join(5)
        self.assertEqual(self.engine.prepares,[((METHOD,),dict(use_inverted=True,use_postgres=True))])
        self.assertEqual(self.engine.calls,[]);self.assertEqual(self.service.health()['phase'],'ready')

    def test_source_urls_are_only_dataset_sources(self):
        self.assertEqual(source_record({'url':['javascript:alert(1)','https://evil.test/']}),('',''))
        self.assertEqual(source_record({'pubmed_id':'123'}),('PubMed','https://pubmed.ncbi.nlm.nih.gov/123/'))
        self.assertEqual(source_record({'url':['https://pubmed.ncbi.nlm.nih.gov.evil.test/']}),('',''))

    def test_all_50_saved_rankings_survive_adapter_exactly(self):
        folder=BACKEND/'results/publication_dedup_v1/official50_v1/queries'
        paths=sorted(folder.glob('*_deduplicated.json'))
        self.assertEqual(len(paths),50)
        for path in paths:
            with self.subTest(query=path.stem):
                saved=json.loads(path.read_text())
                result=dict(query=saved['query'],results=saved['final_papers'],request_latency_seconds=1.)
                visible=present_result(result,'test')['papers']
                self.assertEqual([(p['id'],p['rank'],p['score'],p['title'],p['text']) for p in visible],
                    [(p['document_id'],p['rank'],p.get('score'),p['title'],p['text']) for p in result['results']])


class HTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(); cls.engine=FakeEngine()
        cls.service=SearchService(lambda:cls.engine,FeedbackStore(Path(cls.tmp.name)/'feedback.sqlite3'))
        cls.server=make_server(0,cls.service);cls.port=cls.server.server_port
        cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True);cls.thread.start()
    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown();cls.server.server_close();cls.thread.join();cls.service.close();cls.tmp.cleanup()

    def request(self,path,body=None,headers=None):
        connection=http.client.HTTPConnection('127.0.0.1',self.port,timeout=5)
        connection.request('POST' if body is not None else 'GET',path,
            json.dumps(body) if body is not None else None,headers or {})
        response=connection.getresponse(); data=response.read();status=response.status; returned=dict(response.getheaders());connection.close()
        return status,returned,data

    def session_headers(self):
        status,headers,body=self.request('/api/session');self.assertEqual(status,200)
        return {'Cookie':headers['Set-Cookie'].split(';')[0], 'X-CSRF-Token':json.loads(body)['csrf'],
                'Content-Type':'application/json','Origin':f'http://127.0.0.1:{self.port}'}

    def test_static_files_never_expose_project_or_credentials(self):
        for path in ['/.env.claude','/../app.py','/service.py','/fonts/../../.env.claude']:
            self.assertEqual(self.request(path)[0],404)
        status,headers,html=self.request('/')
        self.assertEqual(status,200);self.assertIn("script-src 'self'",headers['Content-Security-Policy'])
        self.assertNotIn(b'cp-paper-data',html);self.assertNotIn(b'widgetState',html)

    def test_fixed_search_api_rejects_algorithm_controls_and_foreign_origin(self):
        headers=self.session_headers()
        self.assertEqual(self.request('/api/search',{'query':'test','method':'bm25'},headers)[0],400)
        self.assertEqual(self.request('/api/search',{'query':'test'},dict(headers,Origin='https://evil.test'))[0],403)
        self.assertEqual(self.request('/api/search',{'query':'test'},dict(headers,Host='evil.test'))[0],403)
        status,_,body=self.request('/api/search',{'query':'real query'},headers)
        self.assertEqual(status,200);self.assertEqual(len(json.loads(body)['result']['papers']),100)
        self.assertNotIn(b'PRIVATE',body)

    def test_csrf_content_type_and_body_validation(self):
        headers=self.session_headers()
        self.assertEqual(self.request('/api/search',{'query':'test'},dict(headers,**{'X-CSRF-Token':'wrong'}))[0],403)
        self.assertEqual(self.request('/api/search',{'query':'test'},dict(headers,**{'Content-Type':'text/plain'}))[0],415)
        self.assertEqual(self.request('/api/search',{'query':''},headers)[0],400)


if __name__=='__main__':unittest.main()
