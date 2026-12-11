"""Persistent result identity, eviction, invalidation and no-repeat-call checks."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from streamlit_result_cache import CachedSearch,ResultCache,asset_revision
from streamlit_haiku_engine import HaikuStreamlitSearch


def result(name='minilm_haiku',query='example',fallback=False):
    return dict(query=query,model=name,results=[dict(rank=1,document_id='p1',score=None,title='Paper',text='Abstract')],
        request_latency_seconds=4.,haiku_trace=dict(fallback=fallback,api_calls=1,estimated_cost_usd='0.001'))


class CacheStoreTests(unittest.TestCase):
    def test_disk_persistence_no_expiry_independent_copies_and_lru(self):
        with TemporaryDirectory() as folder:
            path=Path(folder)/'cache.sqlite3';store=ResultCache(path,max_entries=2)
            store.put('a',result());store.put('b',result())
            data,_=store.get('a');data['results'][0]['title']='Changed by caller'
            store.put('c',result());self.assertIsNone(store.get('b'))
            self.assertEqual(ResultCache(path).get('a')[0]['results'][0]['title'],'Paper')
            with sqlite3.connect(path) as db:db.execute('UPDATE entries SET created=0')
            self.assertIsNotNone(ResultCache(path).get('a'))

    def test_byte_bound_and_oversized_result(self):
        with TemporaryDirectory() as folder:
            sample=result();size=len(json.dumps(sample,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode())
            store=ResultCache(Path(folder)/'cache.sqlite3',max_bytes=size+1)
            self.assertTrue(store.put('a',sample));self.assertTrue(store.put('b',sample))
            self.assertIsNone(store.get('a'));self.assertIsNotNone(store.get('b'))
            sample['results'][0]['text']='x'*10000;self.assertFalse(store.put('big',sample))


class EngineTests(unittest.TestCase):
    def test_concurrent_repeat_skips_prepare_and_pipeline_and_survives_restart(self):
        with TemporaryDirectory() as folder:
            path=Path(folder)/'cache.sqlite3';engine=CachedSearch(path)
            try:
                with patch.object(CachedSearch,'_result_revision',return_value='same'),\
                     patch.object(CachedSearch,'prepare') as prepare,\
                     patch.object(HaikuStreamlitSearch,'search',return_value=result()) as compute:
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        responses=list(pool.map(lambda _:engine.search('minilm_haiku',' example ',5),range(2)))
                    self.assertEqual(compute.call_count,1);self.assertEqual(prepare.call_count,1)
                    self.assertEqual(sorted(r['result_cache']['hit'] for r in responses),[False,True])
                    self.assertEqual(responses[0]['results'],responses[1]['results'])
                    second=CachedSearch(path)
                    try:
                        hit=second.search('minilm_haiku','example',5)
                        self.assertTrue(hit['result_cache']['hit']);self.assertEqual(compute.call_count,1)
                        self.assertEqual(hit['result_cache']['current_api_calls'],0)
                    finally:second.close()
            finally:engine.close()

    def test_settings_and_revision_invalidate_without_caching_fallbacks(self):
        with TemporaryDirectory() as folder:
            engine=CachedSearch(Path(folder)/'cache.sqlite3');revision=['v1']
            try:
                with patch.object(CachedSearch,'_result_revision',side_effect=lambda *a:revision[0]),\
                     patch.object(CachedSearch,'prepare'),patch.object(HaikuStreamlitSearch,'search',side_effect=lambda *a,**k:result(a[0],a[1])) as compute:
                    engine.search('minilm_haiku','example',5);engine.search('minilm_haiku','example',5)
                    self.assertEqual(compute.call_count,1)
                    engine.search('minilm_haiku','example',10)
                    engine.search('minilm_haiku','example',5,True)
                    engine.search('minilm_haiku','example',5,use_inverted=False)
                    engine.search('minilm_haiku','example',5,use_postgres=False)
                    engine.search('minilm_haiku','different query',5)
                    revision[0]='v2';engine.search('minilm_haiku','example',5)
                    self.assertEqual(compute.call_count,7)
                    compute.side_effect=lambda *a,**k:result(a[0],a[1],True)
                    a=engine.search('minilm_haiku','fallback',5);b=engine.search('minilm_haiku','fallback',5)
                    self.assertFalse(a['result_cache']['stored']);self.assertFalse(b['result_cache']['hit'])
                    self.assertEqual(compute.call_count,9)
            finally:engine.close()

    def test_bad_database_version_is_not_hidden_by_a_cached_result(self):
        with TemporaryDirectory() as folder:
            engine=CachedSearch(Path(folder)/'cache.sqlite3')
            try:
                with patch.object(CachedSearch,'_result_revision',side_effect=ValueError('Unverified data')):
                    with self.assertRaises(ValueError):engine.search('minilm_haiku','example',5)
            finally:engine.close()


class RevisionTests(unittest.TestCase):
    def test_prompt_and_asset_changes_change_revision(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)/'trec';root.mkdir()
            for n in ['data/raw/corpus.jsonl','results/ndcg_improvement/selected_lexical.joblib',
                      'results/ndcg_improvement/lexical_summary.json','resource_pilots/cross_encoder_minilm/model/weights.bin']:
                p=root/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('before')
            with patch('streamlit_result_cache.ROOT',root):
                first=asset_revision()
                with patch('haiku_live_client.SYSTEM','Changed prompt'):self.assertNotEqual(first,asset_revision())
                (root/'resource_pilots/cross_encoder_minilm/model/weights.bin').write_text('after')
                self.assertNotEqual(first,asset_revision())


if __name__=='__main__':unittest.main()
