"""Candidate, fallback, cache and UI checks without neural loads or API calls."""
from contextlib import contextmanager
import ast
import copy
import gc
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from publication_dedup_search import PublicationDedupSearch
from quality_experiment_search import QualitySearch
from streamlit_dedup_engine import DedupCachedSearch, LABEL, LABELS, METHOD
from streamlit_result_cache import CachedSearch

DATA = dict(content_sha256='corpus', ordered_ids_sha256='ids', documents=106)
VERSION = dict(DATA, revision=1)


class Groups:
    def __init__(self):
        self.revision = 'groups-v1'
        self.manifest = {'dataset': DATA}

    def group_for(self, doc):
        return 'a0' if doc == 'alias0' else doc

    def aliases(self, doc):
        return ['a0', 'alias0'] if self.group_for(doc) == 'a0' else [doc]

    def unique_candidates(self, pairs, limit=100):
        seen, result = set(), []
        for doc, score in pairs:
            group = self.group_for(doc)
            if group not in seen:
                result.append((doc, score)); seen.add(group)
                if len(result) == limit: break
        return result


class Records:
    def __init__(self, groups, order_wrong=False):
        self.groups = groups; self.order_wrong = order_wrong; self.calls = []

    @contextmanager
    def snapshot(self):
        yield VERSION

    def request(self, op, ids):
        self.calls.append((op, list(ids)))
        rows = [dict(document_id=d, title='Paper '+d, text='Abstract '+d,
                     metadata={'original_id': d}) for d in ids]
        return list(reversed(rows)) if self.order_wrong else rows


class Worker:
    def __init__(self):
        self.calls = []; self.state = {}; self.close = Mock()

    def rerank(self, query, candidates):
        self.calls.append((query, copy.deepcopy(candidates)))
        return dict(results=[dict(p, rank=i, score=float(len(candidates)-i))
                    for i, p in enumerate(reversed(candidates), 1)], trace={'batch_size': 8})


def fixture(count=105):
    engine = PublicationDedupSearch.__new__(PublicationDedupSearch)
    engine.groups = Groups(); engine.dataset = VERSION
    pool = [('a0', 200.), ('alias0', 199.)] + [(f'a{i}', 199.-i) for i in range(1, count)]
    engine.lexical = Mock(); engine.lexical.search.return_value = pool
    engine.records = Records(engine.groups); engine.minilm = Worker()
    return engine


class FakeHaiku:
    def __init__(self, fallback=False):
        self.calls = []; self.fallback = fallback
        self.close = Mock(); self.prepare = Mock()

    def rerank(self, query, papers):
        self.calls.append((query, copy.deepcopy(papers)))
        ids = [p['document_id'] for p in papers]
        ranked = ids if self.fallback else ids[:20][::-1]+ids[20:]
        return dict(ranking_ids=ranked, trace=dict(fallback=self.fallback, api_calls=0, retried=False,
            seconds=0., estimated_cost_usd='0', known_cost_usd='0', reason='fixture fallback' if self.fallback else None))


class CandidateChecks(unittest.TestCase):
    def test_duplicates_removed_before_cutoff_and_new_candidate_backfills(self):
        engine = fixture()
        result = engine.search('  A scientific question  ', 'minilm', 100)
        engine.lexical.search.assert_called_once_with('A scientific question', 1000)
        candidates = engine.minilm.calls[0][1]
        self.assertEqual(len(candidates), 100)
        self.assertEqual([p['document_id'] for p in candidates], ['a0']+[f'a{i}' for i in range(1, 100)])
        self.assertNotIn('alias0', result['ranking_ids'])
        self.assertEqual(len({p['publication_group'] for p in candidates}), 100)
        self.assertEqual(result['dedup_trace']['duplicate_records_skipped_before_cutoff'], 1)
        original = next(p for p in result['results'] if p['document_id']=='a0')
        self.assertEqual(original['metadata'], {'original_id':'a0'})
        self.assertEqual(original['publication_aliases'], ['a0', 'alias0'])
        self.assertEqual(original['text'], 'Abstract a0')
        self.assertEqual(original['bm25_rank'], 1)

    def test_old_control_can_share_same_worker_without_new_candidate_policy(self):
        engine = fixture()
        old = QualitySearch.search(engine, 'Question', 'minilm', 100)
        new = engine.search('Question', 'minilm', 100)
        self.assertIn('alias0', old['ranking_ids']); self.assertNotIn('alias0', new['ranking_ids'])
        self.assertEqual(len(engine.minilm.calls), 2)
        self.assertEqual(len({engine.groups.group_for(d) for d in new['ranking_ids']}), 100)

    def test_corpus_mismatch_and_unordered_fetch_rejected_before_neural_scoring(self):
        engine = fixture(); engine.dataset = dict(VERSION, documents=99)
        with self.assertRaisesRegex(ValueError, 'groups do not match'):
            engine.search('Question')
        self.assertFalse(engine.minilm.calls)
        engine = fixture(); engine.records.order_wrong = True
        with self.assertRaisesRegex(ValueError, 'records do not match'):
            engine.search('Question')
        self.assertFalse(engine.minilm.calls)

    def test_neural_identity_or_text_changes_rejected(self):
        engine = fixture()
        engine.minilm.rerank = lambda q, c: {'results':[dict(c[0], rank=i, score=1.) for i in range(1,101)]}
        with self.assertRaisesRegex(ValueError, 'candidate identity'):
            engine.search('Question')
        engine = fixture(); native = engine.minilm.rerank
        def changed(q, c):
            r = native(q, c); r['results'][0]['text']='different'; return r
        engine.minilm.rerank = changed
        with self.assertRaisesRegex(ValueError, 'candidate text'):
            engine.search('Question')


class RouteChecks(unittest.TestCase):
    def engine(self, folder, count=105, fallback=False):
        engine = DedupCachedSearch(cache_path=Path(folder)/'cache.sqlite3')
        base = fixture(count)
        engine.publication_groups = base.groups; engine.dedup_engine = base
        engine.haiku_client = FakeHaiku(fallback)
        engine._ensure_dedup = Mock()
        engine.prepare = Mock(return_value={'performed':False})
        engine._result_revision = lambda *args: ('assets', base.groups.revision)
        # The fixture has no native resources to close through QualitySearch.
        base.close = Mock()
        return engine, base

    def test_haiku_receives_unique100_and_compare_uses_same_pass(self):
        with TemporaryDirectory() as folder:
            engine, base = self.engine(folder)
            try:
                result = engine.search(METHOD, 'Question', 10, True)
                self.assertEqual(len(engine.haiku_client.calls), 1)
                sent = engine.haiku_client.calls[0][1]
                self.assertEqual(len(sent), 100)
                self.assertEqual(len({p['publication_group'] for p in sent}), 100)
                self.assertEqual(len({p['publication_group'] for p in result['results']}), 10)
                self.assertEqual(set(result['comparisons']), {'minilm_unique', METHOD})
                self.assertEqual(result['stage_rankings']['haiku'][20:], result['stage_rankings']['minilm'][20:])
                self.assertTrue(all(p['score'] is None for p in result['results']))
            finally: engine.close()

    def test_short_candidate_pool_skips_paid_client_and_preserves_fallback(self):
        with TemporaryDirectory() as folder:
            engine, _ = self.engine(folder, count=8)
            try:
                result = engine.search(METHOD, 'Rare question', 10)
                self.assertEqual(len(result['results']), 8)
                self.assertFalse(engine.haiku_client.calls)
                self.assertTrue(result['haiku_trace']['fallback'])
                self.assertEqual(result['haiku_trace']['api_calls'], 0)
                self.assertTrue(all(p['score'] is not None for p in result['results']))
            finally: engine.close()

    def test_full_result_display_preserves_ranking_prefix_and_cached_request_skips_scoring(self):
        with TemporaryDirectory() as folder:
            engine, base = self.engine(folder)
            try:
                small = engine.search(METHOD, 'Question', 5)
                full = engine.search(METHOD, 'Question', 100)
                self.assertEqual(len(full['results']), 100)
                self.assertEqual(full['results'][:5], small['results'])
                self.assertEqual(full['stage_rankings'], small['stage_rankings'])
                self.assertEqual(len({p['publication_group'] for p in full['results']}), 100)
                self.assertEqual(len(engine.haiku_client.calls), 2)
                self.assertEqual(engine.haiku_client.calls[0][1], engine.haiku_client.calls[1][1])
                self.assertEqual(len(base.minilm.calls), 2)
                cached = engine.search(METHOD, 'Question', 100)
                self.assertTrue(cached['result_cache']['hit'])
                self.assertEqual(cached['results'], full['results'])
                self.assertEqual(len(engine.haiku_client.calls), 2)
                self.assertEqual(len(base.minilm.calls), 2)
            finally: engine.close()

    def test_final_guard_backfills_from_full_order(self):
        with TemporaryDirectory() as folder:
            engine, _ = self.engine(folder)
            try:
                rows = [dict(document_id=d, rank=i) for i,d in enumerate(['a0','alias0','a1','a2'],1)]
                output = engine._unique_rows(rows, 3)
                self.assertEqual([p['document_id'] for p in output], ['a0','a1','a2'])
                self.assertEqual([p['rank'] for p in output], [1,2,3])
            finally: engine.close()

    def test_persistent_hit_skips_model_setup_and_map_revision_invalidates(self):
        with TemporaryDirectory() as folder:
            engine, base = self.engine(folder)
            first = engine.search(METHOD, 'Question', 10)
            self.assertTrue(first['result_cache']['stored'])
            with patch.object(engine,'prepare',side_effect=AssertionError('prepared on hit')), \
                 patch.object(engine,'_ensure_dedup',side_effect=AssertionError('models initialized on hit')):
                second = engine.search(METHOD, 'Question', 10)
            self.assertTrue(second['result_cache']['hit'])
            self.assertEqual(first['results'], second['results'])
            self.assertEqual(len(engine.haiku_client.calls), 1)
            base.groups.revision='groups-v2'
            third = engine.search(METHOD, 'Question', 10)
            self.assertFalse(third['result_cache']['hit'])
            self.assertEqual(len(engine.haiku_client.calls), 2)
            engine.close()

    def test_old_methods_delegate_unchanged(self):
        with TemporaryDirectory() as folder:
            engine = DedupCachedSearch(cache_path=Path(folder)/'cache.sqlite3')
            try:
                expected = {'old':'unchanged'}
                with patch.object(CachedSearch,'search',return_value=expected) as previous:
                    self.assertIs(engine.search('minilm_haiku','Question',10,False,True,True),expected)
                previous.assert_called_once_with('minilm_haiku','Question',10,False,True,True)
            finally:engine.close()

    def test_v1_cached_results_are_not_reused_in_v2_route(self):
        with TemporaryDirectory() as folder:
            engine, _ = self.engine(folder)
            try:
                legacy_key=hashlib.sha256(json.dumps(['publication_unique_v1',('assets','groups-v1'),
                    METHOD,'Question',10,False,True,True],sort_keys=True).encode()).hexdigest()
                self.assertTrue(engine.result_store.put(legacy_key,{'results':[],'request_latency_seconds':123.}))
                result=engine.search(METHOD,'Question',10)
                self.assertFalse(result['result_cache']['hit'])
                self.assertEqual(len(engine.haiku_client.calls),1)
                self.assertEqual(len(result['results']),10)
            finally:engine.close()

    def test_new_and_old_routes_share_one_worker(self):
        with TemporaryDirectory() as folder:
            engine = DedupCachedSearch(cache_path=Path(folder)/'cache.sqlite3')
            groups=Groups(); shared=Worker(); old=Mock(); old.minilm=shared
            engine.minilm_engine=old; engine.minilm_assets=('old-assets',)
            unused=Worker(); new=Mock(); new.minilm=unused
            with patch.object(engine,'_ensure_groups',return_value=groups), \
                 patch.object(engine,'_ensure_minilm'), \
                 patch('streamlit_dedup_engine.file_signature',return_value=('files',)), \
                 patch('streamlit_dedup_engine.PublicationDedupSearch',return_value=new) as factory:
                engine._ensure_dedup(); engine._ensure_dedup()
                self.assertIs(engine.dedup_engine.minilm, shared)
                self.assertIs(engine.minilm_engine.minilm, shared)
                factory.assert_called_once_with(groups=groups,minilm_batch_size=8)
                unused.close.assert_called_once()
            engine.close()


class InterfaceChecks(unittest.TestCase):
    def test_v1_to_v2_resource_factory_transition(self):
        import inspect
        import streamlit as st
        from streamlit.runtime.caching.cache_type import CacheType
        from streamlit.runtime.caching.cache_utils import _make_function_key
        root=Path(__file__).resolve().parent
        namespace={'__name__':'publication_v2_reload_app'}
        def factory(path):
            node=copy.deepcopy(next(n for n in ast.parse(path.read_text()).body
                if isinstance(n,ast.FunctionDef) and n.name=='get_engine'))
            node.decorator_list=[]
            exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),namespace)
            return namespace['get_engine']
        with TemporaryDirectory() as folder:
            legacy=Path(folder)/'app_v1.py'
            legacy.write_text('@st.cache_resource(show_spinner=False)\ndef get_engine(engine_revision="publication_unique_v1"):\n    return CachedSearch()\n')
            old_marker,new_marker=object(),object()
            namespace['CachedSearch']=lambda:old_marker
            old=factory(legacy);previous=st.cache_resource(show_spinner=False)(old)
            try:
                self.assertIs(previous(),old_marker)
                namespace['CachedSearch']=lambda:new_marker
                new=factory(root/'app_lab.py')
                self.assertEqual(inspect.getsource(old).replace('publication_unique_v1','publication_unique_v2'),inspect.getsource(new))
                self.assertNotEqual(_make_function_key(CacheType.RESOURCE,old),_make_function_key(CacheType.RESOURCE,new))
                current=st.cache_resource(show_spinner=False)(new)
                try:self.assertIs(current(),new_marker)
                finally:current.clear()
            finally:previous.clear()

    def test_hot_reload_uses_new_resource_instead_of_old_cached_engine(self):
        import streamlit as st
        from streamlit.runtime.caching.cache_type import CacheType
        from streamlit.runtime.caching.cache_utils import _make_function_key
        root=Path(__file__).resolve().parent
        namespace={'__name__':'publication_reload_app'}
        old_marker,new_marker=object(),object()
        def factory(path):
            tree=ast.parse(path.read_text())
            node=copy.deepcopy(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='get_engine'))
            node.decorator_list=[]
            exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),namespace)
            return namespace['get_engine']
        namespace['CachedSearch']=lambda:old_marker
        old=factory(root/'results/publication_dedup_v1/previous/app.py')
        previous=st.cache_resource(show_spinner=False)(old)
        try:
            self.assertIs(previous(),old_marker)
            namespace['CachedSearch']=lambda:new_marker
            new=factory(root/'app_lab.py')
            self.assertEqual(old.__module__,new.__module__)
            self.assertEqual(old.__qualname__,new.__qualname__)
            self.assertNotEqual(_make_function_key(CacheType.RESOURCE,old),_make_function_key(CacheType.RESOURCE,new))
            current=st.cache_resource(show_spinner=False)(new)
            try:self.assertIs(current(),new_marker)
            finally:current.clear()
        finally:previous.clear()

    def test_unique_default_normal_compare_and_preserved_original_option(self):
        import streamlit as st
        from streamlit.testing.v1 import AppTest
        import haiku_live_client
        root=Path(__file__).resolve().parent
        base=fixture(); ready=dict(preparation_seconds=0.,extra_warmup_seconds=0.,performed=False)
        def ensure(engine):
            engine.dedup_engine=base;engine.publication_groups=base.groups
        def rerank(client,query,papers):return FakeHaiku().rerank(query,papers)
        with TemporaryDirectory() as folder, \
             patch('feedback_store.FEEDBACK_PATH',Path(folder)/'feedback.sqlite3'), \
             patch('streamlit_result_cache.CACHE_PATH',Path(folder)/'cache.sqlite3'), \
             patch.object(DedupCachedSearch,'_result_revision',return_value=('test','groups-v1')), \
             patch.object(DedupCachedSearch,'prepare',return_value=ready), \
             patch.object(DedupCachedSearch,'_ensure_dedup',ensure), \
             patch.object(haiku_live_client.HaikuLiveClient,'rerank',rerank):
            app=AppTest.from_file(str(root/'app_lab.py'),default_timeout=120).run()
            try:
                self.assertFalse(app.exception)
                self.assertEqual(app.selectbox(key='trec_model').value,LABEL)
                self.assertIn('BM25 + MiniLM + Haiku (top 20)',app.selectbox(key='trec_model').options)
                self.assertFalse(app.checkbox(key='compare_versions').value)
                app.text_area[0].set_value('Question');app.selectbox(key='trec_count').select(10)
                app.button[0].click().run()
                self.assertFalse(app.exception);self.assertFalse(app.error)
                normal=app.session_state['trec_result']
                self.assertEqual(normal['model'],METHOD)
                self.assertFalse(normal['comparison_requested'])
                self.assertEqual(len({p['publication_group'] for p in normal['results']}),10)
                app.checkbox(key='compare_versions').check();app.button[0].click().run()
                self.assertFalse(app.exception);self.assertFalse(app.error)
                result=app.session_state['trec_result']
                self.assertEqual(result['model'],METHOD)
                self.assertEqual(len({p['publication_group'] for p in result['results']}),10)
                self.assertEqual(set(result['comparisons']), {'minilm_unique',METHOD})
                self.assertTrue(any('unique papers' in h.value for h in app.subheader))
                self.assertTrue(app.checkbox(key='use_postgres_storage').disabled)
                self.assertTrue(app.checkbox(key='use_inverted_bm25').disabled)
            finally:
                # Avoid fake fixture close going through resources never created.
                base.close=Mock(); st.cache_resource.clear();gc.collect()


if __name__=='__main__':unittest.main()
