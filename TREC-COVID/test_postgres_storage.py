"""Live database boundaries and actual app behavior; run after storage migration."""
import json
import unittest
from unittest.mock import patch
from time import perf_counter

from streamlit.testing.v1 import AppTest
from postgres_record_client import RecordWorker
from streamlit_postgres_engine import PostgresPipeline,ROOT


class StorageChecks(unittest.TestCase):
    def test_missing_id_fails_and_next_snapshot_recovers(self):
        worker=RecordWorker()
        try:
            version=worker.request('begin')
            self.assertEqual(version['documents'],171332)
            with self.assertRaisesRegex(ValueError,'missing'):
                worker.request('fetch',ids=['not-a-real-paper-id'])
            worker.request('begin')
            rows=worker.request('fetch',ids=['02tnwd4m','ug7v899j','02tnwd4m'])
            self.assertEqual([r['document_id'] for r in rows],['02tnwd4m','ug7v899j','02tnwd4m'])
            self.assertEqual(rows[0],rows[2])
            stats=worker.request('finish')
            self.assertEqual(stats['sql_calls'],1)
            self.assertEqual(stats['unique_papers'],2)
            old=worker.state['process'];old.terminate();old.wait(timeout=10)
            self.assertEqual(worker.request('begin'),version)
            self.assertNotEqual(worker.state['process'].pid,old.pid)
            worker.request('finish')
        finally:worker.close()

    def test_text_reaches_tinybert_and_backend_switch_is_safe(self):
        engine=PostgresPipeline()
        queries={q['_id']:q['text'] for q in json.loads((ROOT/'results/semantic_hybrid/queries.json').read_text())}
        observed=[];original=engine.neural.rerank
        def inspect(query,candidates):
            # Compare the actual TinyBERT input with the active PG snapshot.
            records=engine.record_worker.request('fetch',ids=[d['document_id'] for d in candidates])
            self.assertEqual(len(candidates),100)
            for paper,row in zip(candidates,records):
                self.assertEqual((paper['title'],paper['text']),(row['title'],row['text']))
            observed.append(True)
            return original(query,candidates)
        try:
            with patch.object(engine.neural,'rerank',side_effect=inspect):
                prep=engine.prepare('tinybert')
                self.assertTrue(prep['performed'])
                self.assertFalse(engine.prepare('tinybert')['performed'])
                pg=engine.search('tinybert',queries['46'],10)
                self.assertFalse(pg['cached_measurements'])
                self.assertTrue(engine.search('tinybert',queries['46'],10)['cached_measurements'])
            self.assertEqual(len(observed),3) # Two preparation requests and the real query.
            self.assertIsNone(engine.documents)
            files=engine.search('tinybert',queries['46'],10,use_postgres=False)
            self.assertFalse(files['cached_measurements'])
            self.assertEqual([(d['document_id'],d['score']) for d in pg['results']],
                             [(d['document_id'],d['score']) for d in files['results']])
            # Live failures are visible, with the file-backed option still usable.
            with patch.object(engine.record_worker,'request',side_effect=OSError('database unavailable')):
                with self.assertRaisesRegex(OSError,'unavailable'):engine.search('bm25','coronavirus origin',10)
                self.assertEqual(engine.search('bm25','coronavirus origin',10,use_postgres=False)['paper_store'],'files')
            self.assertEqual(engine.search('bm25','coronavirus origin',10)['paper_store'],'postgres')
        finally:engine.close()

    def test_interface_and_file_fallback(self):
        import streamlit as st
        st.cache_resource.clear()
        engines=[];init=PostgresPipeline.__init__
        def capture(self):init(self);engines.append(self)
        try:
            with patch.object(PostgresPipeline,'__init__',capture):
                app=AppTest.from_file(str(ROOT/'app_lab.py'),default_timeout=180).run()
                app.selectbox(key='trec_model').select('Hybrid + TinyBERT').run()
                self.assertFalse(app.exception);self.assertFalse(app.error)
                app.text_area[0].set_value('what is the effect of dexamethasone on COVID-19 patients')
                tick=perf_counter()
                app.button[0].click().run()
                pg_ui_seconds=perf_counter()-tick
                self.assertFalse(app.exception);self.assertFalse(app.error)
                pg=app.session_state['trec_result']
                self.assertEqual(pg['paper_store'],'postgres')
                self.assertEqual(pg['record_lookup']['unique_papers'],100)
                self.assertTrue(any('Paper storage used: PostgreSQL' in c.value for c in app.caption))
                app.checkbox(key='use_postgres_storage').uncheck().run()
                tick=perf_counter()
                app.button[0].click().run()
                file_ui_seconds=perf_counter()-tick
                self.assertFalse(app.exception);self.assertFalse(app.error)
                files=app.session_state['trec_result']
                self.assertEqual(files['paper_store'],'files')
                self.assertEqual([(d['document_id'],d['score']) for d in pg['results']],
                                 [(d['document_id'],d['score']) for d in files['results']])
                (ROOT/'results/postgres_storage/interface_smoke.json').write_text(json.dumps(dict(
                    method='tinybert',query=pg['query'],compare_unused=True,rankings_unchanged=True,
                    postgres=dict(app_test_seconds=pg_ui_seconds,request_seconds=pg['request_latency_seconds']),
                    files=dict(app_test_seconds=file_ui_seconds,request_seconds=files['request_latency_seconds']),
                    timing_limit='One illustrative request per store, not a benchmark; AppTest excludes browser paint.'),indent=2)+'\n')
        finally:
            for engine in engines:engine.close()
            st.cache_resource.clear()


if __name__=='__main__':unittest.main()
