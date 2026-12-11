"""Database/index version boundaries, snapshots, and core-source independence."""
import json
import unittest
from unittest.mock import patch

from postgres_corpus_client import CorpusClient
from postgres_dataset import DatasetDigest,identity
from postgres_index_assets import bundle
from streamlit_database_index_engine import DatabaseIndexSearch


class DatabaseIndexChecks(unittest.TestCase):
    def test_order_and_content_fingerprint_are_sensitive(self):
        row=dict(source_row=1,_id='A',title='Title',text='',metadata={'year':2020})
        a=DatasetDigest();a.add(row)
        b=DatasetDigest();b.add(dict(row,text='Changed'))
        self.assertNotEqual(a.result()['content_sha256'],b.result()['content_sha256'])
        with self.assertRaisesRegex(ValueError,'order'):DatasetDigest().add(dict(row,source_row=2))

    def test_database_version_mismatch_fails_and_does_not_leave_a_snapshot(self):
        engine=DatabaseIndexSearch()
        try:
            expected=bundle();bad=dict(expected,dataset=dict(expected['dataset'],content_sha256='wrong'))
            with patch('streamlit_database_index_engine.bundle',return_value=bad):
                with self.assertRaisesRegex(ValueError,'version differs'):engine.search('bm25','coronavirus origin',10)
            result=engine.search('bm25','coronavirus origin',10)
            self.assertEqual(result['index_source'],'postgres')
            self.assertIsNone(engine.documents)
        finally:engine.close()

    def test_readiness_reuses_resources_and_restarts_stopped_worker(self):
        engine=DatabaseIndexSearch()
        try:
            self.assertTrue(engine.prepare('tinybert')['performed'])
            self.assertFalse(engine.prepare('tinybert')['performed'])
            self.assertIsNone(engine.semantic_cache)
            self.assertIsNone(engine.normal_tinybert_result)
            q='what evidence is there for dexamethasone as a treatment for COVID-19?'
            first=engine.search('tinybert',q,10)
            self.assertFalse(first['cached_measurements'])
            self.assertTrue(engine.search('tinybert',q,10)['cached_measurements'])
            pid=engine.neural.stats()['pid'];engine.neural.close()
            self.assertTrue(engine.prepare('tinybert')['performed'])
            self.assertNotEqual(engine.neural.stats()['pid'],pid)
            after=engine.search('tinybert',q,10)
            self.assertEqual(first['results'],after['results'])
        finally:engine.close()


if __name__=='__main__':unittest.main()
